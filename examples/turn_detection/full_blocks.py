"""Replay deterministic, bounded blocks of full-model speech windows."""

from collections.abc import Callable, Iterator
import contextlib
import dataclasses
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any
import zipfile

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import train_data
from minifield_training.artifacts import files
from minifield_training.batching import contracts
from minifield_training.batching import stream
from minifield_training.core import json_io

_FORMAT = "minifield.turn-blocks/1"
_STREAMS = "minifield.turn-streams/1"
type Window = train_data.Window
type Sessions = dict[str, tuple[int, int]]
type Streams = dict[str, dict[str, Any]]


def _bytes(source: Path | io.BytesIO) -> int:
    with zipfile.ZipFile(source) as archive:
        return sum(item.file_size for item in archive.infolist())


def stream_info(
    path: Path, digest: str, logits: NDArray[np.float32]
) -> dict[str, Any]:
    """Describe a freshly staged FP32 stream supervised only by its teacher."""
    if (
        logits.ndim != 2
        or logits.shape[1] != 8
        or logits.size == 0
        or logits.dtype != np.float32
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected finite teacher scores")
    return {
        "sha256": digest,
        "bytes": _bytes(path),
        "steps": len(logits),
        "class_counts": np.bincount(logits.argmax(1), minlength=8).tolist(),
    }


def metadata_digest(value: object) -> str:
    """Hash canonical JSON metadata for stream and manifest receipts."""
    return json_io.digest(value)


def _check(streams: Streams, hashes: dict[str, object]) -> None:
    if streams.keys() != {k for k in hashes if k.startswith("train/")}:
        raise ValueError("Training stream inventory mismatch")
    for key, row in streams.items():
        counts = row["class_counts"]
        if (
            row["sha256"] != hashes[key]
            or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
            or not isinstance(counts, list)
            or len(counts) != 8
            or any(
                not isinstance(n, int) or isinstance(n, bool) or n < 0
                for n in (row["bytes"], row["steps"], *counts)
            )
            or not row["steps"]
            or row["steps"] != sum(counts)
            or row["bytes"] < row["steps"] * (32 * 128 * 4 + 8 * 4 + 1)
        ):
            raise ValueError(f"Invalid training stream metadata: {key}")


def publish(directory: Path, streams: Streams) -> None:
    """Seal an optional training index against the completed full manifest."""
    hashes = files.read_json(directory, "manifest.json")
    _check(streams, hashes)
    index = {
        "format": _STREAMS,
        "manifest_sha256": metadata_digest(hashes),
        "streams": streams,
    }
    value = {**index, "sha256": metadata_digest(index)}
    path = directory / "streams.json"
    if path.exists() or path.is_symlink():
        saved = files.contained_file(directory, path.name)
        if saved.read_text(encoding="utf-8") != json_io.canonical(value):
            raise ValueError("Training stream metadata changed")
    else:
        files.write_json(path, value)


def _metadata(
    directory: Path, hashes: dict[str, object], digest: str
) -> Streams:
    path = directory / "streams.json"
    if not path.exists() and not path.is_symlink():
        return {}
    index = files.read_json(directory, path.name)
    expected = index.pop("sha256", None)
    if (
        expected != metadata_digest(index)
        or index["format"] != _STREAMS
        or index["manifest_sha256"] != digest
    ):
        raise ValueError("Training stream metadata checksum mismatch")
    streams: Streams = index["streams"]
    _check(streams, hashes)
    return streams


def _detached(row: Window) -> Window:
    return dataclasses.replace(
        row,
        audio=row.audio.copy(),
        logits=row.logits.copy(),
        labels=row.labels.copy(),
    )


@dataclasses.dataclass(frozen=True)
class Training:
    """A fixed population of train windows. Each entry lists bytes and rows."""

    directory: Path
    hashes: dict[str, object]
    sessions: Sessions
    steps: int
    context: int
    limit: int
    balance: tuple[float, ...]
    digest: str
    index_sha256: str
    streams: Streams

    @property
    def windows(self) -> int:
        """Count fresh training windows across all blocks."""
        return sum(size for _, size in self.sessions.values())

    def _groups(self, seed: int) -> Iterator[list[str]]:
        keys = sorted(self.sessions)
        np.random.default_rng(seed).shuffle(keys)
        group: list[str] = []
        used = 0
        for key in keys:
            size = self.sessions[key][0]
            if group and used + size > self.limit:
                yield group
                group = []
                used = 0
            group.append(key)
            used += size
        if group:
            yield group

    def _load(self, keys: list[str]) -> list[Window]:
        records = []
        for key in keys:
            windows, size = _admit(
                self.directory,
                key,
                self.hashes[key],
                self.sessions[key][0],
                self.steps,
                self.context,
            )
            if (size, len(windows)) != tuple(self.sessions[key]):
                raise ValueError("Training block size or window count changed")
            if self.streams:
                row = self.streams[key]
                _validate(windows)
                if (
                    sum(len(w.input_ids) - w.context for w in windows)
                    != row["steps"]
                    or any(
                        w.audio.dtype != np.float32 or np.any(w.labels != -1)
                        for w in windows
                    )
                    or train_data.class_counts(windows).tolist()
                    != row["class_counts"]
                ):
                    raise ValueError(f"Training targets changed: {key}")
            records.extend(windows)
        return records

    def updates(
        self,
        batches: contracts.BatchStrategy[Window],
        seed: int,
        start_update: int,
        *,
        end_update: int | None = None,
    ) -> Iterator[contracts.PhysicalUpdate]:
        """Prefetch one block inside the requested update range."""
        yield from block_updates(
            batches,
            seed,
            start_update,
            end_update,
            self._groups(seed),
            {k: row[1] for k, row in self.sessions.items()},
            self._load,
        )


def block_updates(
    batches: contracts.BatchStrategy[Window],
    seed: int,
    start_update: int,
    end_update: int | None,
    groups: Iterator[list[str]],
    sizes: dict[str, int],
    loader: Callable[[list[str]], list[Window]],
) -> Iterator[contracts.PhysicalUpdate]:
    """Shuffle inside bounded blocks and carry partial batches across them."""
    width = batches.shape.capacity
    start = start_update * width
    stop = sum(sizes.values()) if end_update is None else end_update * width
    schedule = []
    offset = 0
    for index, keys in enumerate(groups):
        if offset >= stop:
            break
        count = sum(sizes[key] for key in keys)
        if offset + count > start:
            span = slice(max(0, start - offset), stop - offset)
            schedule.append((index, keys, span))
        offset += count
    if not schedule or start >= stop:
        return
    tail: list[Window] = []
    blocks = stream.read_ahead(schedule, lambda group: loader(group[1]))
    with contextlib.closing(blocks):
        for i, rows in blocks:
            index, _, span = schedule[i]
            rng = np.random.default_rng([seed, index, 1])
            order = rng.permutation(len(rows))
            current = tail + [rows[j] for j in order[span]]
            cut = len(current) // width * width
            tail = [_detached(row) for row in current[cut:]]
            if cut:
                yield from batches.iter_updates(
                    current[:cut], seed=seed, shuffle=False
                )
            del current, rows
    if tail:
        yield from batches.iter_updates(tail, seed=seed, shuffle=False)


def _admit(
    directory: Path,
    key: str,
    digest: object,
    limit: int,
    steps: int,
    context: int,
) -> tuple[list[Window], int]:
    path = files.contained_file(directory, key)
    with io.BytesIO(path.read_bytes()) as payload:
        if hashlib.sha256(payload.getbuffer()).hexdigest() != digest:
            raise ValueError(f"Artifact SHA-256 mismatch: {key}")
        size = _bytes(payload)
        if size > limit:
            raise ValueError(f"Recording exceeds block budget: {key}")
        payload.seek(0)
        rows = train_data.read_session(
            path, steps, context, mode="full", source=payload
        )
    return rows, size


def _validate(windows: list[Window]) -> None:
    targets = train_data.Targets(768, "full")
    for window in windows:
        targets.validate(window)


def load(
    directory: Path, output: Path, steps: int, context: int, block_mib: int
) -> tuple[dict[str, list[Window]], Training]:
    """Admit each session once and bind the index to the complete manifest."""
    if block_mib < 1 or min(steps, context + 1) < 1:
        raise ValueError("Invalid full block configuration")
    limit = block_mib * 1024**2
    hashes = train_data.inventory(directory)
    keys = train_data.session_keys(hashes)
    digest = metadata_digest(hashes)
    streams = _metadata(directory, hashes, digest)
    output.mkdir(parents=True, exist_ok=True)
    binding = output / "stream-source.json"
    identity = {"sha256": metadata_digest(streams)}
    if binding.exists() or binding.is_symlink():
        bound = files.contained_file(output, binding.name)
        if not streams or json.loads(bound.read_bytes()) != identity:
            raise ValueError("Training stream source changed")
    path = output / "blocks.json"
    records: dict[str, list[Window]] = {"validation": [], "test": []}
    sessions: Sessions = {}
    counts: NDArray[np.int64] = np.zeros(8, np.int64)
    setup = {
        "format": _FORMAT,
        "data_sha256": digest,
        "steps": steps,
        "context": context,
        "block_mib": block_mib,
    }
    cached = path.exists()
    if cached:
        saved = files.read_json(output, path.name)
        if saved["setup"] != setup:
            raise ValueError("Training block inputs changed")
        sessions = saved["sessions"]
        counts = np.asarray(saved["class_counts"], dtype=np.int64)
        if (
            set(sessions) != {key for key in keys if key.startswith("train/")}
            or counts.shape != (8,)
            or np.any(counts < 0)
            or not counts.any()
            or any(not 0 < b <= limit or n < 1 for b, n in sessions.values())
        ):
            raise ValueError("Invalid training block index")
    if streams:
        derived = {}
        totals = np.zeros(8, np.int64)
        for key, info in streams.items():
            if info["bytes"] > limit:
                raise ValueError(f"Recording exceeds block budget: {key}")
            derived[key] = (info["bytes"], (info["steps"] + steps - 1) // steps)
            totals += np.asarray(info["class_counts"], dtype=np.int64)
        if cached and (
            any(tuple(sessions[k]) != v for k, v in derived.items())
            or not np.array_equal(counts, totals)
        ):
            raise ValueError("Training index and stream metadata differ")
        sessions, counts = derived, totals
    for key in keys:
        split = key.split("/")[0]
        if (cached or streams) and split == "train":
            continue
        windows, size = _admit(
            directory, key, hashes[key], limit, steps, context
        )
        if split == "train":
            _validate(windows)
            sessions[key] = (size, len(windows))
            counts += train_data.class_counts(windows)
        else:
            records[split].extend(windows)
        del windows
    if not cached:
        if streams and not binding.exists():
            files.write_json(binding, identity)
        files.write_json(
            path,
            {
                "setup": setup,
                "sessions": sessions,
                "class_counts": counts.tolist(),
            },
        )
    return records, Training(
        directory,
        hashes,
        sessions,
        steps,
        context,
        limit,
        train_data.class_weights(counts),
        digest,
        json_io.digest_file(path),
        streams,
    )
