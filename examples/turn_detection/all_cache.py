"""Extract paired teacher and full-mel training targets in one TPU pass."""

import argparse
import dataclasses
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any

import numpy as np

from examples.turn_detection import all_corpora
from examples.turn_detection import audio_cache
from examples.turn_detection import expand_cache
from examples.turn_detection import prepare
from examples.turn_detection import series
from minifield_training.artifacts import files
from minifield_training.core import json_io

type Record = dict[str, Any]
_LABELS = "teacher-labels"
_FULL = "full"
_OUTPUTS = (_LABELS, _FULL)


def _publish(path: Path, value: Record) -> None:
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError(f"Cache inputs changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        files.write_json(path, value)


def _holdouts(data: Path, recipe: str) -> dict[str, str]:
    """Copy just the original validation and test files, preserving bytes."""
    source = data / _FULL
    manifest = json.loads(
        files.contained_file(source, "manifest.json").read_bytes()
    )
    held = {}
    for split in ("validation", "test"):
        keys = [k for k in manifest if k.startswith(split + "/")]
        if len(keys) != 6:
            raise ValueError(
                "Expected the original 6 validation and 6 test streams"
            )
        for key in keys:
            original = files.contained_file(source, key)
            folder = data / "all/full"
            target = folder / key
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                # Keep an interrupted copy outside the full NPZ inventory.
                with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                    staged = Path(tmp) / "held.npz"
                    shutil.copyfile(original, staged)
                    if json_io.digest_file(staged) != manifest[key]:
                        raise ValueError("Original holdout changed")
                    staged.rename(target)
            else:
                files.verify(folder, [files.FileEntry(key, manifest[key])])
            with np.load(target, allow_pickle=False) as saved:
                version, mode, name, _, bank = json.loads(
                    saved["identity"].item()
                )
                if (version, mode, name, bank) != (
                    "turn-inputs-v1",
                    "full",
                    key,
                    recipe,
                ):
                    raise ValueError("Holdout mel recipe mismatch")
            held[key] = manifest[key]
    return held


@dataclasses.dataclass(frozen=True)
class _Cache:
    """Bind each stream transaction to a fixed input plan and teacher."""

    folder: Path
    digest: str
    pin: str
    filters: prepare.Samples
    recipe: str

    def finish(self, key: str) -> Record:
        """Complete interrupted renames before publishing the receipt last."""
        pending = self.folder / "pending"
        receipt = self.folder / "receipts" / (Path(key).stem + ".json")
        path = pending / "receipt.json"
        if path.is_file():
            row = json.loads(path.read_bytes())
            if (
                receipt.exists()
                or row["key"] != key
                or row["plan"] != self.digest
            ):
                raise ValueError("Unexpected pending cache transaction")
            for kind in _OUTPUTS:
                staged = pending / f"{kind}.npz"
                target = self.folder / kind / key
                target.parent.mkdir(parents=True, exist_ok=True)
                if staged.exists():
                    if target.exists():
                        raise ValueError("Untracked session already present")
                    staged.rename(target)
            receipt.parent.mkdir(exist_ok=True)
            path.rename(receipt)
            pending.rmdir()
        saved: Record = json.loads(
            files.contained_file(
                self.folder, "receipts/" + receipt.name
            ).read_bytes()
        )
        if (
            saved["key"] != key
            or saved["plan"] != self.digest
            or not re.fullmatch("[0-9a-f]{64}", saved[_FULL])
        ):
            raise ValueError("Cache receipt changed")
        files.verify(
            self.folder / _LABELS, [files.FileEntry(key, saved[_LABELS])]
        )
        full = files.contained_file(self.folder / _FULL, key)
        if full.stat().st_size != saved["bytes"]:
            raise ValueError("Truncated mel file")
        return saved

    def extract(
        self, key: str, row: Record, raw_hash: str, engine: Any
    ) -> None:
        """Read, supervise and stage one complete microphone perspective."""
        session = prepare.read_session(
            self.folder / "raw", key, None, self.pin, expected_sha256=raw_hash
        )
        size = len(session.playing)
        if (
            size != row["steps"]
            or int(session.playing.sum())
            != row["playing_steps"][Path(key).stem]
            or np.any(session.labels != -1)
        ):
            raise ValueError("Unexpected playback timeline or training labels")
        teacher = prepare.infer(engine, session)
        mel = audio_cache.mels(session.pcm, self.filters)
        if mel.shape != (size, 32, 128) or not np.isfinite(mel).all():
            raise ValueError("Invalid full mel cache")
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            staging = Path(tmp) / "stream"
            targets = staging / f"{_LABELS}.npz"
            full = staging / f"{_FULL}.npz"
            prepare.save_session(targets, session.identity, teacher)
            teacher_hash = json_io.digest_file(targets)
            identity = json_io.canonical(
                [
                    "turn-direct-mel/1",
                    session.identity,
                    teacher_hash,
                    self.recipe,
                ]
            )
            prepare.save_session(
                full,
                identity,
                {
                    "audio": mel,
                    "playing": session.playing,
                    "logits": teacher["logits"],
                    "labels": session.labels,
                    "mode": np.asarray("full"),
                },
            )
            files.write_json(
                staging / "receipt.json",
                {
                    "plan": self.digest,
                    "key": key,
                    _LABELS: teacher_hash,
                    _FULL: json_io.digest_file(full),
                    "bytes": full.stat().st_size,
                },
            )
            staging.rename(self.folder / "pending")


def _setup(root: Path, runtime: str) -> tuple[_Cache, Record, dict[str, str]]:
    data = root / "datasets"
    folder = data / "all"
    raw = folder / "raw"
    for name in (*_OUTPUTS, "pending", "receipts", "cache.json", "raw"):
        path = folder / name
        if path.resolve() != root.resolve() / "datasets/all" / name or any(
            (path / leaf).is_symlink()
            for leaf in (
                "train",
                "test",
                "validation",
                "manifest.json",
                "parity.json",
            )
        ):
            raise ValueError("Unsafe all-cache path")
    source = files.contained_file(raw, "manifest.json")
    sample: Record = json.loads(source.read_bytes())
    all_corpora.verify(raw, sample, verify_bytes=False, root=root)
    pin = expand_cache.teacher_pin(root, runtime)
    filters, recipe = prepare.mel_inputs()
    identity = json_io.canonical([pin, runtime, "tpu-v1"])
    plan = folder / "cache.json"
    _publish(
        plan,
        {
            "format": "minifield.turn-all-cache/1",
            "training": json_io.digest_file(source),
            "original": json_io.digest_file(
                files.contained_file(data, "full/manifest.json")
            ),
            "teacher": identity,
            "mel": recipe,
        },
    )
    held = _holdouts(data, recipe)
    cache = _Cache(folder, json_io.digest_file(plan), identity, filters, recipe)
    return cache, sample, held


def stage(root: Path, runtime: str, max_recordings: int | None = None) -> None:
    """Publish complete manifests only when every training pair is present."""
    if max_recordings is not None and max_recordings < 1:
        raise ValueError("Expected a positive recording limit")
    cache, sample, held = _setup(root, runtime)
    folder = cache.folder
    records = sample["sessions"]
    expected = set(sample["raw_files"])
    if {Path(k).stem for k in held} & {Path(k).stem for k in expected}:
        raise ValueError("Training and held-out recording IDs overlap")
    pending = folder / "pending"
    if pending.exists():
        if (pending / "receipt.json").exists():
            row = json.loads(
                files.contained_file(pending, "receipt.json").read_bytes()
            )
            if row["key"] not in expected:
                raise ValueError("Unexpected pending stream")
            cache.finish(row["key"])
        else:
            pending.rmdir()
    manifests: dict[str, dict[str, str]] = {_LABELS: {}, _FULL: held.copy()}
    for kind in _OUTPUTS:
        existing = {
            p.relative_to(folder / kind).as_posix()
            for p in (folder / kind).rglob("*.npz")
        }
        allowed = expected | set(manifests[kind])
        if not existing <= allowed:
            raise ValueError("Unexpected cache stream")
        if (folder / kind / "manifest.json").exists() and existing != allowed:
            raise ValueError("Missing published stream")
    processed = steps = 0
    engine = None
    started = time.monotonic()
    for i, (name, record) in enumerate(sorted(records.items()), 1):
        new = False
        for stem in (name, name + "--1"):
            key = f"train/{stem}.npz"
            if not (folder / "receipts" / f"{stem}.json").exists():
                if any((folder / kind / key).exists() for kind in _OUTPUTS):
                    raise ValueError("Missing cache receipt")
                if not new and processed == max_recordings:
                    print(
                        "Paused after",
                        processed,
                        "new recordings",
                        steps,
                        "steps",
                        flush=True,
                    )
                    return
                if engine is None:
                    engine = prepare.load_teacher(
                        root / "models/teacher",
                        json.loads(cache.pin)[0],
                        files.contained_file(
                            root, f"models/tpu_teacher-{runtime[:12]}.zip"
                        ),
                        runtime,
                    )
                    if (
                        engine.report["passed"] is not True
                        or engine.report["manifest_sha256"]
                        != json.loads(cache.pin)[0]
                    ):
                        raise ValueError("Teacher parity failed")
                    _publish(folder / _LABELS / "parity.json", engine.report)
                    print("Teacher parity passed", flush=True)
                cache.extract(key, record, sample["raw_files"][key], engine)
                new = True
                steps += record["steps"]
            receipt = cache.finish(key)
            for kind in _OUTPUTS:
                manifests[kind][key] = receipt[kind]
        if new:
            processed += 1
            if processed == 1 or processed % 10 == 0:
                print(
                    f"Pair {i}/{len(records)}, {steps} new steps in "
                    f"{time.monotonic() - started:.1f}s",
                    flush=True,
                )
    parity = files.contained_file(folder, "teacher-labels/parity.json")
    report = json.loads(parity.read_bytes())
    if (
        report["passed"] is not True
        or report["manifest_sha256"] != json.loads(cache.pin)[0]
    ):
        raise ValueError("Missing successful teacher parity")
    for kind in _OUTPUTS:
        if set(manifests[kind]) != expected | (
            set(held) if kind == _FULL else set()
        ):
            raise ValueError("Incomplete paired cache")
        _publish(folder / kind / "manifest.json", manifests[kind])
    print(
        "Complete", len(records), "pairs", sample["steps"], "steps", flush=True
    )


def main() -> None:
    """Run the cache builder in one guarded TPU subprocess."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runtime-sha256", required=True)
    parser.add_argument("--max-recordings", type=int)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        stage(args.root, args.runtime_sha256, args.max_recordings)
        return
    limit = float(os.environ.setdefault("TURN_MAX_RSS_GIB", "35"))
    if not 0 < limit <= 35:
        parser.error("Expected a host RSS guard up to 35 GiB")
    extra = (
        ()
        if args.max_recordings is None
        else ("--max-recordings", str(args.max_recordings))
    )
    series.invoke(
        "all_cache",
        "--child",
        "--root",
        args.root,
        "--runtime-sha256",
        args.runtime_sha256,
        *extra,
    )


if __name__ == "__main__":
    main()
