"""Replay deterministic, bounded blocks of full-model speech windows."""

from collections.abc import Iterator
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import cast
import zipfile

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import train_data
from minifield_training.artifacts import files
from minifield_training.batching import contracts
from minifield_training.core import json_io

_FORMAT = "minifield.turn-blocks/1"
type Window = train_data.Window
type Sessions = dict[str, tuple[int, int]]


def _detached(row: Window) -> Window:
    # A partial batch must not retain the backing arrays of entire sessions.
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
            entry = files.FileEntry(key, cast(str, self.hashes[key]))
            path = files.verify(self.directory, [entry])[key]
            windows = train_data.read_session(
                path, self.steps, self.context, mode="full"
            )
            if len(windows) != self.sessions[key][1]:
                raise ValueError("Training block window count changed")
            records.extend(windows)
        return records

    def updates(
        self,
        batches: contracts.BatchStrategy[Window],
        seed: int,
        start_update: int,
    ) -> Iterator[contracts.PhysicalUpdate]:
        """Skip consumed blocks without reading them or advancing their RNGs."""
        width = batches.shape.capacity
        skip = start_update * width
        tail: list[Window] = []
        for index, keys in enumerate(self._groups(seed)):
            count = sum(self.sessions[key][1] for key in keys)
            if skip >= count:
                skip -= count
                continue
            rows = self._load(keys)
            rng = np.random.default_rng([seed, index, 1])
            order = rng.permutation(count)
            current = tail + [rows[i] for i in order[skip:]]
            skip = 0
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
    directory: Path, key: str, digest: object, limit: int
) -> tuple[Path, int]:
    entry = files.FileEntry(key, cast(str, digest))
    path = files.verify(directory, [entry])[key]
    with zipfile.ZipFile(path) as archive:
        size = sum(item.file_size for item in archive.infolist())
    if size > limit:
        raise ValueError(f"Recording exceeds block budget: {key}")
    return path, size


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
    digest = hashlib.sha256(json_io.canonical(hashes).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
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
        saved = json.loads(files.contained_file(output, path.name).read_bytes())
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
    for key in keys:
        split = key.split("/")[0]
        if cached and split == "train":
            continue
        source, size = _admit(directory, key, hashes[key], limit)
        windows = train_data.read_session(source, steps, context, mode="full")
        if split == "train":
            _validate(windows)
            sessions[key] = (size, len(windows))
            counts += train_data.class_counts(windows)
        else:
            records[split].extend(windows)
        del windows
    if not cached:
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
    )
