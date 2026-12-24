"""Stage training-only teacher and audio caches in separate TPU processes."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from examples.turn_detection import expansion
from examples.turn_detection import series
from minifield_training.artifacts import files
from minifield_training.core import json_io


def teacher_pin(root: Path, runtime: str) -> str:
    """Match the requested runtime to the original training cache."""
    pin = (
        files.contained_file(root, "teacher-manifest.sha256")
        .read_text(encoding="utf-8")
        .strip()
    )
    if not all(re.fullmatch("[0-9a-f]{64}", s) for s in (pin, runtime)):
        raise ValueError("Invalid manifest or runtime digest")
    labels = root / "teacher-labels"
    manifest = json.loads(
        files.contained_file(labels, "manifest.json").read_bytes()
    )
    key = next((k for k in sorted(manifest) if k.startswith("train/")), None)
    if not key:
        raise ValueError("Missing original teacher training sessions")
    path = files.contained_file(labels, key)
    if json_io.digest_file(path) != manifest[key]:
        raise ValueError("Original training label checksum changed")
    with np.load(path, allow_pickle=False) as archive:
        version, name, _, identity, _ = json.loads(archive["identity"].item())
    if (
        version != "turn-v1"
        or name != key
        or identity != json_io.canonical([pin, runtime, "tpu-v1"])
    ):
        raise ValueError("Teacher pins differ from original training")
    return pin


def _counts(labels: Path, steps: int) -> None:
    """Count all training intervals after verification, in state ID order."""
    raw = np.zeros(8, np.int64)
    decoded = np.zeros_like(raw)
    for path in sorted((labels / "train").glob("*.npz")):
        with np.load(path, allow_pickle=False) as record:
            raw += np.bincount(record["logits"].argmax(axis=1), minlength=8)
            decoded += np.bincount(record["decoded"], minlength=8)
    if raw.sum() != steps or decoded.sum() != steps:
        raise ValueError("Teacher counts differ from expansion timeline")
    print(
        "Expansion steps",
        steps,
        "argmax",
        raw.tolist(),
        "decoded",
        decoded.tolist(),
        flush=True,
    )


def stage(root: Path, runtime: str, output: Path) -> None:
    """Resume expansion only, then verify and combine both cache modes."""
    extra = root / "datasets/expansion"
    source, scratch = root.resolve(), output.resolve()
    if (
        output.is_symlink()
        or scratch.is_relative_to(source)
        or source.is_relative_to(scratch)
    ):
        raise ValueError("Use a separate scratch path")
    for name in ("teacher-labels", "features", "upper", "full"):
        folder = extra / name
        if folder.resolve() != source / "datasets/expansion" / name or any(
            (folder / leaf).is_symlink()
            for leaf in ("train", "manifest.json", "parity.json")
        ):
            raise ValueError("Unsafe expansion cache path")
    pin = teacher_pin(root, runtime)
    sample = expansion.verify(root)
    raw = extra / "raw"
    labels = extra / "teacher-labels"
    features = extra / "features"
    model = root / "models/d1-omni"
    common = (
        "--raw",
        raw,
        "--targets",
        labels,
        "--manifest-sha256",
        pin,
        "--runtime-sha256",
        runtime,
        "--train-only",
    )
    if (
        not (labels / "manifest.json").is_file()
        or not (labels / "parity.json").is_file()
    ):
        series.invoke(
            "prepare",
            "teacher",
            "--runtime",
            root / f"models/tpu_teacher-{runtime[:12]}.zip",
            "--model",
            root / "models/teacher",
            *common,
        )
    if not (features / "manifest.json").is_file():
        series.invoke(
            "prepare",
            "features",
            "--model",
            model,
            "--features",
            features,
            *common,
        )
    if not all(
        (extra / name / "manifest.json").is_file() for name in ("upper", "full")
    ):
        series.invoke(
            "upper_cache",
            "--model",
            model,
            "--raw",
            raw,
            "--features",
            features,
            "--upper",
            extra / "upper",
            "--full",
            extra / "full",
            "--train-only",
        )
    series.invoke("combine", "--root", root, "--output", output)
    _counts(labels, sample["steps"])


def main() -> None:
    """Use the experiment's mounted Drive root and ordinary Colab scratch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--runtime-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    drive = Path("/content/drive")
    if (
        args.root.resolve()
        != (drive / "MyDrive/Minifield/LFM-Turn-Detection").resolve()
    ):
        parser.error("Expected the mounted Minifield experiment root")
    scratch = args.output.resolve()
    if not scratch.is_relative_to("/content") or scratch.is_relative_to(drive):
        parser.error("Expected local /content scratch outside Drive")
    stage(args.root, args.runtime_sha256, args.output)


if __name__ == "__main__":
    main()
