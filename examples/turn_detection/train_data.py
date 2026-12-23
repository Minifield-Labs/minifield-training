"""Admit per-session features and compile overlapping causal histories."""

from collections.abc import Sequence
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from minifield_training.artifacts import files
from minifield_training.batching import contracts
from minifield_training.batching import dense
from minifield_training.core import json_io

SPLITS = ("train", "validation", "test")


@dataclasses.dataclass(frozen=True)
class Window:
    """Playback bits and microphone vectors with private teacher supervision."""

    id: str
    session: str
    input_ids: tuple[int, ...]
    audio: NDArray[np.float32] | NDArray[np.float16]
    logits: NDArray[np.float32]
    labels: NDArray[np.int32]
    context: int


@dataclasses.dataclass(frozen=True)
class Targets:
    """Supply the remaining dense arrays; context never counts as a target."""

    width: int

    def validate(self, example: Window) -> None:
        """Require one well-formed teacher row per 320 ms interval."""
        size = len(example.input_ids)
        if (
            example.audio.shape != (size, 4, self.width)
            or example.logits.shape != (size, 8)
            or example.labels.shape != (size,)
            or not 0 <= example.context < size
            or not np.isfinite(example.audio).all()
            or not np.isfinite(example.logits).all()
            or np.any((example.labels < -1) | (example.labels >= 8))
        ):
            raise ValueError(f"Invalid feature window: {example.id}")

    def allocate(self, shape: contracts.BatchShape) -> contracts.HostBatch:
        """Use finite padding and an explicit zero supervision mask."""
        dims = (
            shape.microbatches,
            shape.rows_per_microbatch,
            shape.sequence_length,
        )
        return {
            "audio": np.zeros((*dims, 4, self.width), np.float32),
            "logits": np.zeros((*dims, 8), np.float32),
            "labels": np.full(dims, -1, np.int32),
            "score": np.zeros(dims, np.bool_),
        }

    def write(
        self,
        targets: contracts.HostBatch,
        slot: tuple[int, int],
        example: Window,
    ) -> None:
        """Place observation and target arrays without shifting a timestep."""
        length = len(example.input_ids)
        for field in ("audio", "logits", "labels"):
            targets[field][slot][:length] = getattr(example, field)
        targets["score"][slot][example.context : length] = True


def windows(
    session: str,
    audio: NDArray[np.float32] | NDArray[np.float16],
    playing: NDArray[np.bool_],
    logits: NDArray[np.float32],
    labels: NDArray[np.int32],
    *,
    steps: int,
    context: int,
) -> list[Window]:
    """Include up to context earlier intervals; score each interval once."""
    size = len(playing)
    if (
        steps < 1
        or context < 0
        or size < 1
        or playing.shape != (size,)
        or playing.dtype != np.bool_
        or audio.ndim != 3
        or audio.shape[:2] != (size, 4)
        or audio.dtype not in (np.float16, np.float32)
        or logits.shape != (size, 8)
        or logits.dtype != np.float32
        or labels.shape != (size,)
        or not np.issubdtype(labels.dtype, np.signedinteger)
        or np.any((labels < -1) | (labels >= 8))
    ):
        raise ValueError(f"Invalid session: {session}")
    result = []
    for start in range(0, size, steps):
        left = max(0, start - context)
        span = slice(left, start + steps)
        result.append(
            Window(
                f"{session}:{start}",
                session,
                tuple(int(value) for value in playing[span]),
                audio[span],
                logits[span],
                labels[span].astype(np.int32, copy=False),
                start - left,
            )
        )
    return result


def verified_manifest(directory: Path) -> dict[str, object]:
    """Reject incomplete split inventories and tampered session bytes."""
    manifest = files.contained_file(directory, "manifest.json")
    hashes = json_io.object_map(
        json.loads(manifest.read_text(encoding="utf-8"))
    )
    expected = frozenset(
        f"{split}/{path.name}"
        for split in SPLITS
        for path in (directory / split).glob("*.npz")
    )
    files.verify(
        directory,
        (
            files.FileEntry(key, cast(str, value))
            for key, value in hashes.items()
        ),
        expected_paths=expected,
    )
    if not all(
        any(key.startswith(split + "/") for key in hashes) for split in SPLITS
    ):
        raise ValueError("Missing sessions in a required split")
    return hashes


def read(
    directory: Path, steps: int, context: int
) -> tuple[dict[str, list[Window]], str]:
    """Bind resume to split membership, stable order and exact cache bytes."""
    data: dict[str, list[Window]] = {}
    hashes = verified_manifest(directory)
    seen: set[str] = set()
    for split in SPLITS:
        rows: list[Window] = []
        for key in sorted(hashes):
            if not key.startswith(split + "/"):
                continue
            path = directory / key
            if path.stem in seen:
                raise ValueError(f"Session repeated across splits: {path.stem}")
            seen.add(path.stem)
            with np.load(path, allow_pickle=False) as archive:
                playing = archive["playing"]
                labels = archive.get(
                    "labels", np.full(len(playing), -1, np.int32)
                )
                rows.extend(
                    windows(
                        path.stem,
                        archive["audio"],
                        playing,
                        archive["logits"],
                        labels,
                        steps=steps,
                        context=context,
                    )
                )
        data[split] = rows
    return data, hashlib.sha256(json_io.canonical(hashes).encode()).hexdigest()


def tiny(rows: int) -> dict[str, list[Window]]:
    """Create independent synthetic sessions, including a partial final row."""
    rng = np.random.default_rng(543)
    data = {}
    for split in SPLITS:
        size = 2 * rows * 3 - 1 if split == "train" else 7
        labels = np.arange(size, dtype=np.int32) % 8
        data[split] = windows(
            split,
            rng.normal(size=(size, 4, 8)).astype(np.float32),
            labels % 2 == 0,
            5 * np.eye(8, dtype=np.float32)[labels],
            labels,
            steps=3,
            context=1,
        )
    return data


def batches(
    rows: int, steps: int, width: int, microbatches: int = 1
) -> dense.DenseBatchStrategy[Window]:
    """Treat one binary playback token as one audio step for dense packing."""
    return dense.DenseBatchStrategy(
        contracts.BatchShape(microbatches, rows, steps, 0, 2), Targets(width)
    )


def balancing(windows_: Sequence[Window]) -> tuple[float, ...]:
    """Cap inverse square-root weighting at 3x the most common class."""
    counts = np.zeros(8, dtype=np.int64)
    for window in windows_:
        labels = window.labels[window.context :]
        teacher = np.argmax(window.logits[window.context :], axis=-1)
        counts += np.bincount(
            np.where(labels < 0, teacher, labels), minlength=8
        )
    return tuple(
        float(x) for x in np.minimum(3, np.sqrt(counts.max() / counts.clip(1)))
    )
