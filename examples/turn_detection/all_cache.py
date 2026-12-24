"""Extract paired teacher and full-mel training targets in one TPU pass."""

import argparse
from concurrent import futures
import dataclasses
import errno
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
from examples.turn_detection import full_blocks
from examples.turn_detection import prelabel
from examples.turn_detection import prepare
from minifield_training.artifacts import files
from minifield_training.core import json_io

type Record = dict[str, Any]
type Job = tuple[int, str, Record]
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


def _stage_file(source: Path, target: Path) -> Path:
    """Sync an unpublished sibling. Retry only a pre-intent partial copy."""
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_suffix(".part")
    if target.exists() or target.is_symlink() or staged.is_symlink():
        raise ValueError(f"Unexpected cache destination: {target}")
    staged.unlink(missing_ok=True)
    with source.open("rb") as local, staged.open("xb") as output:
        shutil.copyfileobj(local, output, length=1024**2)
        output.flush()
        try:
            os.fsync(output.fileno())
        except OSError as error:
            # Some mounted filesystems don't implement fsync.
            if error.errno not in (errno.ENOSYS, errno.ENOTSUP, errno.EINVAL):
                raise
    if staged.stat().st_size != source.stat().st_size:
        raise ValueError(f"Incomplete cache copy: {target}")
    return staged


@dataclasses.dataclass(frozen=True)
class _Cache:
    """Bind each stream transaction to a fixed input plan and teacher."""

    folder: Path
    digest: str
    pin: str
    filters: prepare.Samples
    recipe: str

    def commit(self, key: str, path: Path, *, legacy: bool = False) -> None:
        """Finish an interrupted transaction without replacing a final file."""
        row = json.loads(path.read_bytes())
        receipt = self.folder / "receipts" / (Path(key).stem + ".json")
        if (
            receipt.exists()
            or receipt.is_symlink()
            or row["key"] != key
            or row["plan"] != self.digest
        ):
            raise ValueError("Unexpected pending cache transaction")
        for kind in _OUTPUTS:
            target = self.folder / kind / key
            target.parent.mkdir(parents=True, exist_ok=True)
            staged = (
                path.parent / f"{kind}.npz"
                if legacy
                else target.with_suffix(".part")
            )
            if staged.is_symlink() or target.is_symlink():
                raise ValueError("Unsafe staged cache file")
            if staged.exists():
                if target.exists():
                    raise ValueError("Untracked session already present")
                staged.rename(target)
        self.check(key, row)
        receipt.parent.mkdir(exist_ok=True)
        path.rename(receipt)

    def check(self, key: str, saved: Record) -> None:
        """Verify a transaction against current storage before publication."""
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
        if "stream" in saved or "stream_sha256" in saved:
            info = saved.get("stream")
            if (
                not isinstance(info, dict)
                or info.get("sha256") != saved[_FULL]
                or full_blocks.metadata_digest(info)
                != saved.get("stream_sha256")
            ):
                raise ValueError("Changed stream metadata")

    def finish(self, key: str) -> Record:
        """Verify an existing receipt and its files."""
        receipt = "receipts/" + Path(key).stem + ".json"
        saved: Record = json.loads(
            files.contained_file(self.folder, receipt).read_bytes()
        )
        self.check(key, saved)
        return saved

    def extract(
        self,
        session: prepare.Session,
        row: Record,
        engine: Any,
        store: prelabel.Store | None = None,
    ) -> Record:
        """Supervise and stage a single verified microphone perspective."""
        key = session.key
        size = len(session.playing)
        if session.labels.shape != (size,) or np.any(session.labels != -1):
            raise ValueError("Unexpected training labels")
        teacher = (
            None if store is None else store.read(key, session.identity, row)
        )
        if teacher is None:
            teacher = prepare.infer(engine, session)
        mel = audio_cache.mels(session.pcm, self.filters)
        if (
            mel.dtype != np.float32
            or mel.shape != (size, 32, 128)
            or not np.isfinite(mel).all()
        ):
            raise ValueError("Invalid full mel cache")
        with tempfile.TemporaryDirectory() as local:
            staging = Path(local)
            targets = staging / f"{_LABELS}.npz"
            full = Path(local) / f"{_FULL}.npz"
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
            digest = json_io.digest_file(full)
            with np.load(full, allow_pickle=False) as archive:
                logits = archive["logits"]
                if not np.array_equal(logits, teacher["logits"]):
                    raise ValueError("Stored supervision changed")
                info = full_blocks.stream_info(full, digest, logits)
            receipt = {
                "plan": self.digest,
                "key": key,
                _LABELS: teacher_hash,
                _FULL: digest,
                "bytes": full.stat().st_size,
                "stream": info,
                "stream_sha256": full_blocks.metadata_digest(info),
            }
            path = staging / "receipt.json"
            files.write_json(path, receipt)
            intent = self.folder / "receipts" / (Path(key).stem + ".intent")
            if intent.exists() or intent.is_symlink():
                raise ValueError("Unexpected unfinished transaction")
            for kind in _OUTPUTS:
                _stage_file(staging / f"{kind}.npz", self.folder / kind / key)
            _stage_file(path, intent).rename(intent)
            self.commit(key, intent)
            return receipt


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
                "streams.json",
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


def _schedule(records: Record, done: set[str], limit: int | None) -> list[Job]:
    """Reserve only the next requested pairs before starting any reads."""
    jobs: list[Job] = []
    pairs = 0
    for index, (name, row) in enumerate(sorted(records.items()), 1):
        keys = (f"train/{name}.npz", f"train/{name}--1.npz")
        missing = [key for key in keys if key not in done]
        if missing:
            if pairs == limit:
                break
            pairs += 1
            jobs.extend((index, key, row) for key in missing)
    return jobs


def _produce(
    cache: _Cache,
    sample: Record,
    jobs: list[Job],
    receipts: Record,
    engine: Any,
    store: prelabel.Store | None,
) -> None:
    """Overlap one CPU read with inference, keeping commits in source order."""

    def load(job: Job) -> prepare.Session:
        _, key, row = job
        return prelabel.stream(
            cache.folder / "raw", key, row, sample["raw_files"][key], cache.pin
        )

    steps = pairs = 0
    total = len(sample["sessions"])
    started = time.monotonic()
    with futures.ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(load, jobs[0])
        for i, (index, key, record) in enumerate(jobs):
            session = pending.result()
            if i + 1 < len(jobs):
                pending = worker.submit(load, jobs[i + 1])
            receipts[key] = cache.extract(session, record, engine, store)
            del session
            steps += record["steps"]
            if i + 1 < len(jobs) and jobs[i + 1][0] == index:
                continue
            pairs += 1
            if pairs == 1 or pairs % 10 == 0:
                print(
                    f"Pair {index}/{total}, {steps} new steps in "
                    f"{time.monotonic() - started:.1f}s",
                    flush=True,
                )


def stage(
    root: Path,
    runtime: str,
    max_recordings: int | None = None,
    *,
    prelabels: bool = False,
) -> None:
    """Publish complete manifests only when every training pair is present."""
    if max_recordings is not None and max_recordings < 1:
        raise ValueError("Expected a positive recording limit")
    cache, sample, held = _setup(root, runtime)
    folder = cache.folder
    records = sample["sessions"]
    expected = set(sample["raw_files"])
    if {Path(k).stem for k in held} & {Path(k).stem for k in expected}:
        raise ValueError("Training and held-out recording IDs overlap")
    _recover(cache, expected)
    manifests: dict[str, dict[str, str]] = {_LABELS: {}, _FULL: held.copy()}
    # Use directory listings instead of probing 3 missing paths per new key.
    done = {f"train/{p.stem}.npz" for p in (folder / "receipts").glob("*.json")}
    if not done <= expected:
        raise ValueError("Unexpected cache receipt")
    for kind in _OUTPUTS:
        existing = {
            p.relative_to(folder / kind).as_posix()
            for p in (folder / kind).rglob("*.npz")
        }
        if existing != done | set(manifests[kind]):
            raise ValueError("Cache stream and receipt inventories differ")
        if (folder / kind / "manifest.json").exists() and done != expected:
            raise ValueError("Missing published stream")
    receipts = {key: cache.finish(key) for key in sorted(done)}
    jobs = _schedule(records, done, max_recordings)
    if jobs:
        engine = prelabel.teacher(root, json.loads(cache.pin)[0], runtime)
        store = prelabel.Store.open(root, engine.report) if prelabels else None
        _publish(folder / _LABELS / "parity.json", engine.report)
        print("Teacher parity passed", flush=True)
        _produce(cache, sample, jobs, receipts, engine, store)
        for key, receipt in receipts.items():
            if cache.finish(key) != receipt:
                raise ValueError(f"Receipt changed during extraction: {key}")
        for key in held:
            copied = files.contained_file(folder / _FULL, key)
            original = files.contained_file(folder.parent / _FULL, key)
            if copied.stat().st_size != original.stat().st_size:
                raise ValueError(f"Truncated holdout: {key}")
    if receipts.keys() != expected:
        if max_recordings is None:
            raise ValueError("Incomplete paired cache")
        print(
            "Paused after",
            max_recordings,
            "new recordings",
            sum(row["steps"] for _, _, row in jobs),
            "steps",
            flush=True,
        )
        return
    for key, receipt in receipts.items():
        for kind in _OUTPUTS:
            manifests[kind][key] = receipt[kind]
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
    missing = sum("stream" not in r for r in receipts.values())
    if missing:
        print(
            f"Legacy receipts missing stream metadata: {missing}. "
            "Training will index the verified files.",
            flush=True,
        )
    else:
        full_blocks.publish(
            folder / _FULL, {k: r["stream"] for k, r in receipts.items()}
        )
    print(
        "Complete", len(records), "pairs", sample["steps"], "steps", flush=True
    )


def _recover(cache: _Cache, expected: set[str]) -> None:
    folder = cache.folder
    pending = folder / "pending"
    if pending.exists():
        if (pending / "receipt.json").exists():
            row = json.loads(
                files.contained_file(pending, "receipt.json").read_bytes()
            )
            if row["key"] not in expected:
                raise ValueError("Unexpected pending stream")
            cache.commit(row["key"], pending / "receipt.json", legacy=True)
        pending.rmdir()
    for intent in (folder / "receipts").glob("*.intent"):
        key = f"train/{intent.stem}.npz"
        if key not in expected or intent.is_symlink():
            raise ValueError("Unexpected cache intent")
        cache.commit(key, intent)


def main() -> None:
    """Run the cache builder in one guarded TPU subprocess."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runtime-sha256", required=True)
    parser.add_argument("--max-recordings", type=int)
    parser.add_argument("--prelabels", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        stage(
            args.root,
            args.runtime_sha256,
            args.max_recordings,
            prelabels=args.prelabels,
        )
        return
    extra = ["--prelabels"] if args.prelabels else []
    if args.max_recordings is not None:
        extra.extend(["--max-recordings", str(args.max_recordings)])
    prelabel.launch(parser, "all_cache", args.root, args.runtime_sha256, *extra)


if __name__ == "__main__":
    main()
