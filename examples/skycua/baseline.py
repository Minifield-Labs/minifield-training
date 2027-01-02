"""Compare the released d1 box API on the SkyCUA grounding holdout."""

import argparse
import importlib.metadata
import os
from pathlib import Path
import tempfile
import time
from typing import Any
import zipfile

import numpy as np
from PIL import Image
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from examples.skycua import batch
from examples.skycua import compare
from examples.skycua import corpus
from examples.skycua import decisions
from examples.skycua import images
from examples.skycua import metrics
from examples.skycua import parity
from examples.skycua import policy
from examples.skycua import records
from examples.skycua import schedule
from examples.skycua import screenspot
from examples.skycua import stage
from examples.skycua import transfer
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types
from minifield_training.models.d1_omni import pretrained
from minifield_training.strategies import pretrained as loading


def prepare(root: Path) -> None:
    """Fetch only pinned public reference metadata and reuse staged weights."""
    # pylint: disable-next=import-outside-toplevel
    from huggingface_hub import snapshot_download

    metadata = root / "reference"
    model = pretrained.BASE
    snapshot_download(
        repo_id=model.model_id,
        revision=model.revision,
        token=False,
        local_dir=str(metadata),
        allow_patterns=["*.py", "*.json", "*.jinja"],
    )
    weights = metadata / "model.safetensors"
    if not weights.exists():
        weights.hardlink_to(files.contained_file(root / "model", weights.name))
    with tempfile.TemporaryDirectory() as folder:
        loading.stage_reference(
            metadata,
            Path(folder) / "check",
            model,
            pretrained.REFERENCE_METADATA_SHA256,
        )
    print("VERIFIED_REFERENCE", model.revision, flush=True)


def decode(answers: list[dict[str, Any]]) -> types.HostBatch:
    """Interpret the official presence gate and use each box center as point."""
    boxes = np.full((len(answers), 4), -1.0, np.float32)
    actions = np.full(len(answers), records.ACTIONS.index("absent"), np.int32)
    for i, item in enumerate(answers):
        result = item["answers"]["target"]
        if result["type"] != "box" or not 0 <= result["found"] <= 1:
            raise ValueError("Invalid reference answer")
        box = result["box"]
        if box is None:
            if result["found"] >= 0.5:
                raise ValueError("Missing reference box")
            continue
        if result["found"] < 0.5 or not (
            0 <= box["left"] < box["right"] <= 1
            and 0 <= box["top"] < box["bottom"] <= 1
        ):
            raise ValueError("Invalid reference box")
        boxes[i] = [box[key] for key in ("left", "top", "right", "bottom")]
        actions[i] = records.ACTIONS.index("click")
    return {
        "action": actions,
        "point": (boxes[:, :2] + boxes[:, 2:]) * 0.5,
        "box": boxes,
    }


def instruction(prompt: str, no_header: bool) -> str:
    """Optionally remove the task mode, platform and orientation prefix."""
    if not no_header:
        return prompt
    head, separator, body = prompt.partition(": ")
    if not separator or not head.startswith("Find (") or not body:
        raise ValueError("Unexpected grounding prompt")
    return body


def ask_boxes(
    model: Any, inputs: list[tuple[str, Image.Image]], no_header: bool
) -> types.HostBatch:
    """Ask the released box question for each visible prompt and RGB frame."""
    requests = []
    for prompt, image in inputs:
        target = {"type": "box", "instructions": instruction(prompt, no_header)}
        requests.append((None, {"target": target}, [image]))
    answers = model.system_one_batch(requests, set_size=1)
    if len(answers) != len(inputs):
        raise ValueError("Lost a reference answer")
    return decode(answers)


def screen_reference(
    model: Any,
    root: Path,
    size: tuple[int, int],
    batch_size: int,
    no_header: bool,
) -> dict[str, Any]:
    """Use the trained policy's scoring, image sizes and screenshot groups."""
    policy.validate_canvas(*size)
    overlap = files.read_json(root, "overlap.json")
    count = 0

    def infer(
        archive: zipfile.ZipFile, tasks: list[screenspot.Item]
    ) -> types.HostBatch:
        nonlocal count
        inputs = []
        for item in tasks:
            source = screenspot.load_image(archive, item.filename)
            rgb = images.canvas(source, size)
            inputs.append((item.record.prompt, Image.fromarray(rgb)))
        result = ask_boxes(model, inputs, no_header)
        count += len(inputs)
        if count % 40 == 0:
            print("BOXES", count, flush=True)
        return result

    output = screenspot.evaluate(
        infer, batch_size, root / "screenspot", overlap
    )
    return dict(
        output,
        revision=screenspot.REVISION,
        overlap=json_io.digest(overlap),
        size=list(size),
        no_header=no_header,
    )


def evaluate(
    model: Any, root: Path, size: int, no_header: bool
) -> dict[str, object]:
    """Score independent questions with the same pixels as the new policy."""
    data = root / "data"
    rows = corpus.grounding_validation(data)
    tokenizer = Tokenizer.from_file(str(root / "model" / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    report = metrics.Report()
    screens = metrics.Screens()
    start = time.monotonic()
    count = 0
    with images.Images(
        data, 512, 768, max_open=256, cache_bytes=256 << 20
    ) as reader:
        for step in schedule.batches("grounding", rows, size):
            actual = step.rows[: step.valid]
            inputs = [
                (
                    row.prompt,
                    Image.fromarray(
                        reader.load(row.image, portrait=step.portrait)
                    ),
                )
                for row in actual
            ]
            predictions = ask_boxes(model, inputs, no_header)
            labels = batch.pack(actual, tokenizer, 224)
            labels["valid"] = np.ones(len(actual), np.bool_)
            hits = report.update_grounding(predictions, labels)
            screens.update(actual, hits)
            count += len(actual)
            if count == size or count % 40 == 0 or count == len(rows):
                print(
                    "BASELINE",
                    count,
                    len(rows),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    return {
        "grounding": report.result(),
        "screens": screens.result(),
        "no_header": no_header,
    }


def run(
    root: Path,
    output: Path,
    size: int,
    check_only: bool,
    no_header: bool,
    *,
    snapshot: Path | None = None,
    detach: bool = False,
    versus: Path | None = None,
    text_tasks: bool = False,
    screen_size: list[int] | None = None,
) -> None:
    """Use only the verified offline directory for the released Python code."""
    if (
        os.environ.get("JAX_PLATFORMS") != "cpu"
        or os.environ.get("HF_HUB_OFFLINE") != "1"
    ):
        raise ValueError("Use CPU and disable Hub network access")
    with tempfile.TemporaryDirectory() as folder:
        pinned = Path(folder) / "pinned_d1"
        loading.stage_reference(
            root / "reference",
            pinned,
            pretrained.BASE,
            pretrained.REFERENCE_METADATA_SHA256,
        )
        os.environ["HF_MODULES_CACHE"] = str(Path(folder) / "modules")
        # pylint: disable-next=import-outside-toplevel
        import torch  # type: ignore[import-not-found]

        # pylint: disable-next=import-outside-toplevel
        from transformers import AutoModel

        model = AutoModel.from_pretrained(
            str(pinned),
            trust_remote_code=True,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32,
        ).eval()
        report: dict[str, object] = {
            "base": pretrained.BASE.revision,
            "data": stage.DATA_REVISION,
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
            "parity": parity.compare(model, pinned),
        }
        if snapshot is not None:
            weights = {
                k: v.detach().numpy()
                for k, v in model.state_dict().items()
                if k.startswith(
                    (
                        "model.vision_tower.",
                        "model.multi_modal_projector.",
                        "model.language_model.",
                    )
                )
            }
            report["transfer"] = transfer.install(weights, snapshot, detach)
            print("TRANSFER", json_io.canonical(report["transfer"]), flush=True)
        if text_tasks:
            with torch.inference_mode():
                report["decisions"] = decisions.evaluate(
                    model, root / "decisions", size, versus
                )
        elif screen_size:
            width, height = screen_size
            with torch.inference_mode():
                report.update(
                    screen_reference(
                        model, root, (width, height), size, no_header
                    )
                )
            if versus:
                prior = files.read_json(versus.parent, versus.name)
                if any(
                    report[k] != prior[k]
                    for k in ("revision", "overlap", "size")
                ):
                    raise ValueError("Mismatched screen benchmark")
                report["paired"] = compare.paired(
                    json_io.object_map(report["screens"]), prior["screens"]
                )
        elif not check_only:
            with torch.inference_mode():
                report.update(evaluate(model, root, size, no_header))
            if versus:
                original = files.read_json(versus.parent, versus.name)
                if (
                    original["no_header"] != no_header
                    or original["base"] != report["base"]
                    or original["data"] != report["data"]
                ):
                    raise ValueError("Native reference has different inputs")
                report["paired"] = compare.paired(
                    json_io.object_map(report["screens"]), original["screens"]
                )
        files.write_json(output, report)
        print(
            "REFERENCE",
            json_io.canonical(
                {
                    k: v
                    for k, v in report.items()
                    if k not in ("screens", "decisions")
                }
            ),
            flush=True,
        )


def main() -> None:
    """Prepare the reference snapshot or evaluate it offline on the CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--no-header", action="store_true")
    parser.add_argument("--decisions", action="store_true")
    parser.add_argument(
        "--screenspot", type=int, nargs=2, metavar=("WIDTH", "HEIGHT")
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--detach-adapter", action="store_true")
    parser.add_argument("--versus", type=Path)
    args = parser.parse_args()
    if args.decisions and (args.parity_only or args.no_header or args.prepare):
        parser.error("Use --decisions independently of the grounding options")
    if args.screenspot and any(
        (args.decisions, args.parity_only, args.prepare, args.snapshot)
    ):
        parser.error("Use --screenspot with the original model only")
    if args.detach_adapter and not args.snapshot:
        parser.error("Provide --snapshot to detach its adapter")
    if args.prepare:
        prepare(args.root)
        return
    if not args.output or args.output.exists() or args.batch_size < 1:
        parser.error("Specify a fresh --output and positive --batch-size")
    run(
        args.root,
        args.output,
        args.batch_size,
        args.parity_only,
        args.no_header,
        snapshot=args.snapshot,
        detach=args.detach_adapter,
        versus=args.versus,
        text_tasks=args.decisions,
        screen_size=args.screenspot,
    )


if __name__ == "__main__":
    main()
