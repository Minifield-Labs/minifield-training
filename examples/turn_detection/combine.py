"""Build independent scratch caches with an expanded training split."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np

from examples.turn_detection import expansion
from examples.turn_detection import train_data
from minifield_training.artifacts import files
from minifield_training.core import json_io

_MODES = ("features", "full")
type Record = dict[str, Any]


def _pair(
    directory: Path, key: str, steps: int, hashes: Record, raw: str
) -> tuple[str, str]:
    """Check feature provenance and keep mel and frozen timelines aligned."""
    with (
        np.load(directory / "features" / key, allow_pickle=False) as features,
        np.load(directory / "full" / key, allow_pickle=False) as full,
    ):
        source, recipe, target = json.loads(features["identity"].item())
        version, name, digest, pin, duration = json.loads(source)
        expected = [
            "turn-inputs-v1",
            "full",
            key,
            hashes["features"][key],
            recipe,
        ]
        if (
            version != "turn-v1"
            or name != key
            or duration != steps
            or target != hashes["teacher-labels"][key]
            or digest != raw
            or "mode" in features
            or full["mode"].item() != "full"
            or json.loads(full["identity"].item()) != expected
            or features["playing"].shape != (steps,)
            or np.any(np.not_equal(features["labels"], -1))
            or any(
                not np.array_equal(features[k], full[k])
                for k in ("playing", "labels", "logits")
            )
        ):
            raise ValueError(
                f"Cache identity or supervision mismatch for {key}"
            )
    return pin, recipe


def _inventory(root: Path) -> tuple[Record, Record, dict[str, Path]]:
    data = root / "datasets"
    extra = data / "expansion"
    sample = expansion.verify(root)
    original = json.loads(
        files.contained_file(data, "raw/manifest.json").read_bytes()
    )
    manifests = {}
    combined: Record = {mode: {} for mode in _MODES}
    origins = {}
    seen = set()
    recipes = set()
    for base, index in ((data, original), (extra, sample)):
        added = base == extra
        labels = (extra if added else root) / "teacher-labels"
        folders = {mode: base / mode for mode in _MODES}
        folders["teacher-labels"] = labels
        for folder in (*folders.values(), base / "raw"):
            path = files.contained_file(folder, "manifest.json")
            manifests[path.relative_to(root).as_posix()] = json_io.digest_file(
                path
            )
        hashes = {
            mode: train_data.verified_manifest(path, train_only=added)
            for mode, path in folders.items()
        }
        steps = {
            row["split"] + "/" + stem + ".npz": row["steps"]
            for row in index["sessions"].values()
            for stem in row["playing_steps"]
        }
        if any(entries.keys() != steps.keys() for entries in hashes.values()):
            raise ValueError(
                "Feature, mel and teacher inventories must match raw"
            )
        for key, count in steps.items():
            stem = Path(key).stem
            if stem in seen:
                raise ValueError(f"Recording collision at {key}")
            seen.add(stem)
            origins[key] = base
            raw_hash = (
                sample["raw_files"][key]
                if added
                else json_io.digest_file(
                    files.contained_file(base / "raw", key)
                )
            )
            recipes.add(_pair(base, key, count, hashes, raw_hash))
        for mode in _MODES:
            combined[mode].update(hashes[mode])
    if len(recipes) != 1:
        raise ValueError("Teacher or feature recipe changed")
    return manifests, combined, origins


def _verify(output: Path, manifests: Record, combined: Record) -> None:
    receipt = files.contained_file(output, "inputs.json")
    if json.loads(receipt.read_bytes()) != manifests:
        raise ValueError("Combined cache inputs changed")
    for mode in _MODES:
        if train_data.verified_manifest(output / mode) != combined[mode]:
            raise ValueError("Combined cache inventory changed")


def build(root: Path, output: Path) -> None:
    """Verify both inputs and atomically publish an independent scratch tree."""
    source = root.resolve()
    dest = output.resolve()
    if (
        output.is_symlink()
        or dest.is_relative_to(source)
        or source.is_relative_to(dest)
    ):
        raise ValueError("Use separate experiment and scratch directories")
    manifests, combined, origins = _inventory(source)
    if dest.exists():
        _verify(dest, manifests, combined)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        staged = Path(scratch) / "combined"
        for mode in _MODES:
            for key, base in origins.items():
                target = staged / mode / key
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(files.contained_file(base / mode, key), target)
            files.write_json(staged / mode / "manifest.json", combined[mode])
        files.write_json(staged / "inputs.json", manifests)
        _verify(staged, manifests, combined)
        staged.rename(dest)


def main() -> None:
    """Prepare both caches from the mounted Colab experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.output)
    print("Verified training expansion at", args.output, flush=True)


if __name__ == "__main__":
    main()
