"""Quarantine teacher targets from completed intake batches on one TPU."""

import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any

import numpy as np

from examples.turn_detection import all_corpora
from examples.turn_detection import expand_cache
from examples.turn_detection import prepare
from examples.turn_detection import recording_pool
from examples.turn_detection import series
from minifield_training.artifacts import files
from minifield_training.core import json_io

type Record = dict[str, Any]


def teacher(root: Path, pin: str, runtime: str) -> Any:
    """Load the pinned local implementation and require its parity report."""
    engine = prepare.load_teacher(
        root / "models/teacher",
        pin,
        files.contained_file(root, f"models/tpu_teacher-{runtime[:12]}.zip"),
        runtime,
    )
    if (
        engine.report["passed"] is not True
        or engine.report["manifest_sha256"] != pin
    ):
        raise ValueError("Teacher parity failed")
    return engine


def stream(
    raw: Path,
    key: str,
    row: Record,
    digest: str,
    pin: str,
    *,
    flat: bool = False,
) -> prepare.Session:
    """Require matching PCM, teacher horizon and playback counts."""
    session = prepare.read_session(
        raw, key, None, pin, expected_sha256=digest, flat=flat
    )
    if (
        len(session.playing) != row["steps"]
        or int(session.playing.sum()) != row["playing_steps"][Path(key).stem]
        or np.any(session.labels != -1)
    ):
        raise ValueError("Unexpected playback timeline or training labels")
    return session


def _digest(value: object) -> str:
    return hashlib.sha256(json_io.canonical(value).encode()).hexdigest()


def _validate(arrays: prepare.Arrays, size: int) -> None:
    fields = {"aggregated", "decoded", "ctx_chunk", "reset_prefix"}
    if set(arrays) != fields | {"logits", "reset_reason"}:
        raise ValueError("Unexpected teacher fields")
    logits = arrays["logits"]
    if (
        logits.shape != (size, 8)
        or logits.dtype != np.float32
        or not np.isfinite(logits).all()
        or arrays["reset_reason"].dtype.kind != "U"
        or arrays["reset_reason"].shape != (size,)
        or any(
            arrays[k].shape != (size,) or arrays[k].dtype != np.int32
            for k in fields
        )
        or np.any(np.less(arrays["ctx_chunk"], 0))
        or any(
            np.any(
                np.less(arrays[k], -1 if k == "reset_prefix" else 0)
                | np.greater_equal(arrays[k], 8)
            )
            for k in ("aggregated", "decoded", "reset_prefix")
        )
    ):
        raise ValueError("Invalid teacher arrays")


@dataclasses.dataclass(frozen=True)
class Store:
    """Each entry commits both its provenance and labels in one rename."""

    folder: Path
    plan: str
    parity: str

    @classmethod
    def open(cls, root: Path, report: Record) -> "Store":
        """Bind quarantined targets to the same corpus and parity run."""
        folder = root / "datasets/all/prelabels"
        if folder.resolve() != root.resolve() / "datasets/all/prelabels":
            raise ValueError("Unsafe provisional cache")
        plan = files.contained_file(root, "datasets/all/plan.json")
        return cls(folder, json_io.digest_file(plan), _digest(report))

    def _entry(self, key: str) -> Path:
        path = self.folder / Path(key).stem
        if path.is_symlink() or path.parent != self.folder:
            raise ValueError("Unsafe prelabel entry")
        return path

    def _source(self, identity: str, row: Record) -> Record:
        return {
            "format": "minifield.prelabel/1",
            "plan": self.plan,
            "parity": self.parity,
            "batch": row["batch"],
            "identity": identity,
        }

    def read(
        self, key: str, identity: str, row: Record
    ) -> prepare.Arrays | None:
        """Only a missing entry falls back to fresh inference."""
        path = self._entry(key)
        if not path.exists():
            return None
        receipt = json.loads(
            files.contained_file(path, "receipt.json").read_bytes()
        )
        digest = receipt.pop("sha256")
        if receipt != self._source(identity, row):
            raise ValueError("Prelabel provenance changed")
        labels = files.verify(path, [files.FileEntry("targets.npz", digest)])
        arrays = prepare.load_session(labels["targets.npz"], identity)
        _validate(arrays, row["steps"])
        return arrays

    def write(self, session: prepare.Session, row: Record, engine: Any) -> None:
        """Never place tentative labels in the final training inventory."""
        arrays = prepare.infer(engine, session)
        _validate(arrays, row["steps"])
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            entry = Path(tmp) / "entry"
            targets = entry / "targets.npz"
            prepare.save_session(targets, session.identity, arrays)
            receipt = self._source(session.identity, row)
            receipt["sha256"] = json_io.digest_file(targets)
            files.write_json(entry / "receipt.json", receipt)
            entry.rename(self._entry(session.key))


def _snapshot(pool: Path) -> tuple[Path, set[str] | None]:
    """Freeze the read location and the publication boundary at launch."""
    raw = pool / "raw"
    train = raw / "train"
    manifest = raw / "manifest.json"
    if any(path.is_symlink() for path in (raw, train, manifest)):
        raise ValueError("Unsafe raw publication path")
    if manifest.exists():
        return manifest, set()
    if not train.exists():
        return train, None
    return manifest, set(os.listdir(train))


def stage(root: Path, runtime: str, through_batch: int) -> None:
    """Process one prefix from either staged or moved streams."""
    data = root / "datasets"
    pool = data / "all"
    lock = all_corpora.checked_plan(data)
    boundary, moved = _snapshot(pool)
    batches = list(all_corpora.batches(lock, _digest(lock)))
    if not 1 <= through_batch <= len(batches):
        raise ValueError("Invalid batch prefix")
    if boundary.exists():
        print("Reached publication boundary")
        return
    held = recording_pool.holdouts(data)
    pin = expand_cache.teacher_pin(root, runtime)
    engine = teacher(root, pin, runtime)
    identity = json_io.canonical([pin, runtime, "tpu-v1"])
    store = Store.open(root, engine.report)
    if store.plan != _digest(lock):
        raise ValueError("Changed intake plan")
    store.folder.mkdir(exist_ok=True)
    print("Teacher parity passed", flush=True)
    started = time.monotonic()
    count = steps = 0
    for number, (batch, request) in enumerate(batches[:through_batch], 1):
        directory = pool / "staging" / batch
        if boundary.exists() or not directory.exists():
            print("Reached intake boundary", number, flush=True)
            return
        path = files.contained_file(pool, f"staging/{batch}/batch.json")
        receipt = json.loads(path.read_bytes())
        if receipt["request"] != request:
            raise ValueError("Changed intake batch")
        rows = receipt["sessions"]
        excluded = all_corpora.blocked(rows, held)
        for name in sorted(rows.keys() - excluded):
            row = rows[name]
            if (
                row["batch"] != batch
                or row["source"] != request["source"]
                or not re.fullmatch("[0-9a-f]{64}", row["session_hash"])
                or name != row["source"] + "-" + row["session_hash"][:24]
            ):
                raise ValueError("Unexpected staged recording")
            for stem in (name, name + "--1"):
                if boundary.exists():
                    print("Reached publication boundary", flush=True)
                    return
                if moved is not None and stem + ".npz" not in moved:
                    continue
                key = f"train/{stem}.npz"
                digest = row["hashes"][stem]
                expected = prepare.session_identity(
                    key, digest, identity, row["steps"]
                )
                if store.read(key, expected, row) is not None:
                    continue
                try:
                    session = stream(
                        directory if moved is None else pool / "raw",
                        key,
                        row,
                        digest,
                        identity,
                        flat=moved is None,
                    )
                except (FileNotFoundError, ValueError):
                    if moved is None and boundary.exists():
                        print("Reached publication boundary", flush=True)
                        return
                    raise
                store.write(session, row, engine)
                count += 1
                steps += row["steps"]
        print(
            f"Batch {number}/{through_batch}, {count} new streams, "
            f"{steps} steps in {time.monotonic()-started:.1f}s",
            flush=True,
        )


def launch(
    parser: argparse.ArgumentParser,
    name: str,
    root: Path,
    runtime: str,
    *extra: str,
) -> None:
    """Run a single labeling child with the same host memory cutoff."""
    limit = float(os.environ.setdefault("TURN_MAX_RSS_GIB", "35"))
    if not 0 < limit <= 35:
        parser.error("Expected a host RSS guard up to 35 GiB")
    series.invoke(
        name, "--child", "--root", root, "--runtime-sha256", runtime, *extra
    )


def main() -> None:
    """Launch opt-in provisional labeling separately from CPU ingestion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runtime-sha256", required=True)
    parser.add_argument("--through-batch", type=int, required=True)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        stage(args.root, args.runtime_sha256, args.through_batch)
    else:
        launch(
            parser,
            "prelabel",
            args.root,
            args.runtime_sha256,
            "--through-batch",
            str(args.through_batch),
        )


if __name__ == "__main__":
    main()
