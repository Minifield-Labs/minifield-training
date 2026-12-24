"""Run named LoRA trials against B on the original validation timeline."""

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any

from examples.turn_detection import combine
from examples.turn_detection import series
from examples.turn_detection import train
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from examples.turn_detection import validation
from minifield_training.artifacts import files
from minifield_training.checkpoints import bundle
from minifield_training.core import json_io
from minifield_training.models.d1_omni import pretrained

type Record = dict[str, Any]
_BASE = train.Settings(rows=1)
_TRIAL = dataclasses.replace(_BASE, checkpoint_every=1000)
TRIALS = {
    "attention64": dataclasses.replace(_TRIAL, rank=64, placement="attention"),
    "conv64": dataclasses.replace(_TRIAL, rank=64, placement="conv"),
    "all128": dataclasses.replace(_TRIAL, rank=128),
    "all256": dataclasses.replace(_TRIAL, rank=256),
    "lr32": dataclasses.replace(_TRIAL, learning_rate=5e-5),
    "rare32": dataclasses.replace(_TRIAL, rare_extra=0.2),
    "expanded32": _TRIAL,
    "expanded-rare32": dataclasses.replace(_TRIAL, rare_extra=0.2),
}


def _digest(data: Path) -> str:
    hashes = train_data.verified_manifest(data)
    return hashlib.sha256(json_io.canonical(hashes).encode()).hexdigest()


def _selected(
    run: Path, expected: train.Settings, digest: str
) -> tuple[Path, Record]:
    """Check the pinned source, export and reload evidence before scoring."""
    recipe = json.loads(files.contained_file(run, "run.json").read_bytes())
    if (
        recipe["format"] != "minifield.turn-lora/1"
        or recipe["source"] != dataclasses.asdict(pretrained.BASE)
        or train.Settings(**recipe["settings"]) != expected
        or recipe["alpha"] != expected.rank * 2
        or recipe["states"] != list(train_model.STATES)
        or recipe["data_sha256"] != digest
    ):
        raise ValueError(f"Unexpected training recipe at {run}")
    if expected.rare_extra and recipe["exposure_sha256"] != json_io.digest_file(
        files.contained_file(run, "exposure.json")
    ):
        raise ValueError("Exposure draws changed")
    config = bundle.inspect(
        run / "adapter", expected_files=frozenset({"model.safetensors"})
    )
    if any(config.get(k) != v for k, v in recipe.items()):
        raise ValueError("Export differs from training metadata")
    step = config["step"]
    if not isinstance(step, int) or isinstance(step, bool):
        raise ValueError("Invalid adapter step")
    events = [
        json.loads(line)
        for line in files.contained_file(run, "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    sizes = {int(e["epoch_size"]) for e in events if "epoch_size" in e}
    selected = {e["selected_step"] for e in events if "selected_step" in e}
    if len(sizes) != 1 or selected != {step}:
        raise ValueError("Missing epoch size or verified export event")
    size = sizes.pop()
    if size < 1 or step not in range(size, size * (expected.epochs + 1), size):
        raise ValueError("Selected step must end a validation epoch")
    return files.contained_file(
        run, f"evaluations/validation-{step:08d}.npz"
    ), {
        "run_sha256": json_io.digest_file(run / "run.json"),
        "adapter_sha256": json_io.digest_file(run / "adapter/config.json"),
        "selected_step": step,
        "epoch_size": size,
        "planned_updates": size * expected.epochs,
    }


def _enroll(
    path: Path, request: Record, revision: str, *, verify_only: bool
) -> Record:
    if path.exists():
        enrolled = json.loads(path.read_bytes())
        if enrolled != {**request, "revision": enrolled["revision"]}:
            raise ValueError("Trial inputs changed")
        if (
            enrolled["revision"] != revision
            and not (path.parent / "adapter/config.json").exists()
        ):
            raise ValueError(
                "Resume a partial trial from its original revision"
            )
        return dict(enrolled)
    if verify_only:
        raise ValueError("Missing trial enrollment")
    if path.parent.exists() and any(path.parent.iterdir()):
        raise ValueError("Refusing to adopt an existing untracked trial")
    path.parent.mkdir(parents=True, exist_ok=True)
    enrolled = {**request, "revision": revision}
    files.write_json(path, enrolled)
    return enrolled


def _launch(
    root: Path,
    data: Path,
    run: Path,
    settings: train.Settings,
    platform: str,
    probe_only: bool,
) -> None:
    args = (
        "--platform",
        platform,
        "--model",
        root / "models/d1-omni",
        "--data",
        data,
        "--output",
        run,
        "--rows",
        str(settings.rows),
        "--rank",
        str(settings.rank),
        "--placement",
        settings.placement,
        "--rare-extra",
        str(settings.rare_extra),
        "--checkpoint-every",
        str(settings.checkpoint_every),
        "--learning-rate",
        str(settings.learning_rate),
        "--epochs",
        str(settings.epochs),
    )
    if (probe_only or settings.rank >= 128) and not any(
        (run / "checkpoints").glob("step-*/manifest.json")
    ):
        series.invoke("train", *args, "--max-steps", "2", "--trace-phases")
    if not probe_only:
        series.invoke("train", *args)


def _verified_export_event(run: Path) -> bool:
    """An interruption can leave a bundle awaiting its first reload."""
    if not (run / "adapter/config.json").exists():
        return False
    events = files.contained_file(run, "events.jsonl")
    with events.open(encoding="utf-8") as stream:
        return any(
            "selected_step" in json.loads(line)
            for line in stream
            if line.strip()
        )


def tune(
    root: Path,
    names: list[str],
    revision: str,
    *,
    combined: Path | None = None,
    platform: str = "tpu",
    probe_only: bool = False,
    verify_only: bool = False,
) -> None:
    """Resume each requested trial and freeze a comparison against B."""
    if probe_only and verify_only:
        raise ValueError("Choose probing or verification")
    if (
        not names
        or len(set(names)) != len(names)
        or not set(names) <= TRIALS.keys()
    ):
        raise ValueError("Choose distinct named trials")
    if not re.fullmatch("[a-f0-9]{40}", revision) or platform not in (
        "tpu",
        "gpu",
    ):
        raise ValueError("Invalid revision or platform")
    for stage in ("comparison", "challenge"):
        files.contained_file(root, f"evaluations/{stage}/summary.json")
    original = root / "datasets/features"
    digest = _digest(original)
    reference, baseline = _selected(series.paths(root)["B"], _BASE, digest)
    baseline["validation_sha256"] = json_io.digest_file(reference)
    caches = {False: (original, digest)}
    if any(name.startswith("expanded") for name in names):
        if combined is None or not combined.is_dir():
            raise ValueError("Expanded trials require --combined")
        combine.build(root, combined)
        caches[True] = combined / "features", _digest(combined / "features")
    reports = root / "evaluations/tuning"
    if not verify_only:
        reports.mkdir(parents=True, exist_ok=True)
    for name in names:
        data, data_hash = caches[name.startswith("expanded")]
        settings = TRIALS[name]
        run = root / "checkpoints/tuning" / name
        path = reports / f"{name}.json"
        request = _enroll(
            run / "trial.json",
            {
                "name": name,
                "baseline": baseline,
                "settings": dataclasses.asdict(settings),
                "model": dataclasses.asdict(pretrained.BASE),
                "data_sha256": data_hash,
                "platform": platform,
            },
            revision,
            verify_only=verify_only,
        )
        if not _verified_export_event(run):
            if verify_only or path.exists():
                raise ValueError("Published trial lost its adapter")
            _launch(root, data, run, settings, platform, probe_only)
            if probe_only:
                continue
        trace, evidence = _selected(run, settings, data_hash)
        paired = validation.compare(reference, [trace])
        paired["reference"]["path"] = reference.relative_to(root).as_posix()
        paired["candidates"][0]["path"] = trace.relative_to(root).as_posix()
        result = {"trial": request, "export": evidence, **paired}
        if path.exists():
            if json.loads(path.read_bytes()) != result:
                raise ValueError("Published validation results changed")
        elif verify_only:
            raise ValueError("Missing completed validation result")
        else:
            files.write_json(path, result)
        metrics = paired["candidates"][0]
        print(
            name, evidence, metrics["agreement"], metrics["actions"], flush=True
        )


def main() -> None:
    """Use the notebook's pinned checkout and separate training processes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--trial", choices=TRIALS, action="append", required=True
    )
    parser.add_argument("--combined", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--platform", choices=("tpu", "gpu"), default="tpu")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--probe-only", action="store_true")
    action.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()
    if args.revision is not None and args.revision != head:
        parser.error("Requested revision differs from checkout")
    tune(
        args.root,
        args.trial,
        head,
        combined=args.combined,
        platform=args.platform,
        probe_only=args.probe_only,
        verify_only=args.verify_only,
    )


if __name__ == "__main__":
    main()
