"""Score one selected full-corpus run outside the locked comparison matrix."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from examples.turn_detection import compressed
from examples.turn_detection import finalist
from examples.turn_detection import independent
from examples.turn_detection import series
from examples.turn_detection import train_full
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.engine import training_run

type Record = dict[str, Any]


def _read(root: Path, key: str) -> Record:
    return json_io.object_map(
        json.loads(files.contained_file(root, key).read_bytes())
    )


def _inputs(root: Path, run: str) -> dict[str, str]:
    base = f"checkpoints/full-all/{run}"
    selected = _read(root, f"{base}/selected.json")
    step = selected["selected_step"]
    descriptor = f"{base}/checkpoints/step-{step:08d}/manifest.json"
    recipe = _read(root, f"{base}/run.json")
    settings = recipe["settings"]
    if (settings["steps"], settings["context"]) != (32, 8):
        raise ValueError("Expected 32 scoring steps with 8 steps of context")
    receipt = f"{base}/evaluations/native-test-receipt.json"
    native = train_full.native_receipt(root / base, step)
    if _read(root, receipt) != native:
        raise ValueError("Native test receipt changed")
    keys = [
        receipt,
        f"{base}/blocks.json",
        f"{base}/evaluations/validation-{step:08d}.json",
        "datasets/all/cache.json",
        "datasets/all/raw/manifest.json",
        "datasets/all/full/manifest.json",
        "datasets/full/manifest.json",
        *finalist.baseline_inputs(root),
    ]
    inputs = {
        key: json_io.digest_file(files.contained_file(root, key))
        for key in keys
    }
    inputs.update({f"{base}/{key}": digest for key, digest in native.items()})
    checkpoint = _read(root, descriptor)
    plan = _read(root, "datasets/all/cache.json")
    if (
        recipe["format"] != "minifield.turn-full/1"
        or recipe["settings"]["metric"] != "agreement/macro_f1"
        or selected["checkpoint"] != f"checkpoints/step-{step:08d}"
        or selected["identity"] != inputs[f"{base}/run.json"]
        or checkpoint["identity"] != selected["identity"]
        or checkpoint["step"] != step
        or recipe["blocks_sha256"] != inputs[f"{base}/blocks.json"]
        or recipe["data_sha256"] != inputs["datasets/all/full/manifest.json"]
        or plan["original"] != inputs["datasets/full/manifest.json"]
        or plan["training"] != inputs["datasets/all/raw/manifest.json"]
    ):
        raise ValueError("Full training source changed")
    original = _read(root, "datasets/full/manifest.json")
    expanded = _read(root, "datasets/all/full/manifest.json")
    for split in ("validation/", "test/"):
        held = {k: v for k, v in original.items() if k.startswith(split)}
        supplied = {k: v for k, v in expanded.items() if k.startswith(split)}
        if len(held) != 6 or held != supplied:
            raise ValueError("Full training holdouts changed")
    return inputs


def score(root: Path, run: str, revision: str) -> Record:
    """Publish one complete receipt or verify the existing immutable result."""
    variant = "full-all-" + run
    if not independent.FULL.fullmatch(variant):
        raise ValueError("Invalid full run name")
    output = root / "evaluations/full-all" / run
    if output.resolve() != root.resolve() / "evaluations/full-all" / run:
        raise ValueError("Unsafe full evaluation directory")
    inputs = _inputs(root, run)
    source = root / "checkpoints/full-all" / run
    if output.exists():
        receipt = _read(output, "receipt.json")
        if receipt["revision"] != revision or receipt["inputs"] != inputs:
            raise ValueError("Full evaluation inputs changed")
        independent.supplemental_trace(root, variant, "independent")
        return _read(output, "metrics.json")
    training_run.require_devices(1, "tpu")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / run
        stage.mkdir()
        for ext in ("json", "npz"):
            key = f"checkpoints/full-all/{run}/evaluations/adapted-test.{ext}"
            target = stage / f"test.{ext}"
            shutil.copyfile(root / key, target)
            if json_io.digest_file(target) != inputs[key]:
                raise ValueError("Full test trace changed during copy")
        loaded = compressed.load_winner("full", source, root / "models/d1-omni")
        result = finalist.measure(root, loaded, stage / "test.npz", stage)
        metrics = _read(stage, "test.json")
        if any(
            result["replay"]["agreement"][key] != metrics["agreement/" + key]
            for key in ("accuracy", "macro_f1")
        ):
            raise ValueError("Full test scores changed")
        groups = result["independent"]["corpora"]
        if {k: v["conversations"] for k, v in groups.items()} != {
            "turn": 12,
            "v2": 12,
            "processed": 12,
        }:
            raise ValueError("Unexpected independent cohort")
        files.write_json(stage / "metrics.json", result)
        files.write_json(
            stage / "receipt.json",
            {
                "revision": revision,
                "inputs": inputs,
                "files": {
                    p.name: json_io.digest_file(p) for p in stage.iterdir()
                },
            },
        )
        stage.rename(output)
    return result


def main() -> None:
    """Bound host usage and run only the selected experiment on the TPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 < float(os.environ.setdefault("TURN_MAX_RSS_GIB", "35")) <= 35:
        parser.error("Expected a host RSS limit up to 35 GiB")
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()
    if args.revision != head:
        parser.error("Requested revision differs from checkout")
    if not args.child:
        series.invoke(
            "all_eval",
            "--child",
            "--root",
            args.root,
            "--run",
            args.run,
            "--revision",
            head,
        )
        return
    result = score(args.root, args.run, head)
    print(
        args.run,
        "test macro F1",
        result["replay"]["agreement"]["macro_f1"],
        "routing correct",
        result["decisions"]["correct"],
        "challenge",
        result["challenge"]["groups"]["Pooled"],
        flush=True,
    )


if __name__ == "__main__":
    main()
