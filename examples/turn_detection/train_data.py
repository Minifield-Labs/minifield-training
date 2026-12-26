"""Admit per-session features and compile overlapping causal histories."""

from collections.abc import Sequence
import dataclasses
import io
import json
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from minifield_training.artifacts import files
from minifield_training.batching import contracts
from minifield_training.batching import dense
from minifield_training.core import json_io
from minifield_training.models.d1_omni import audio as encoder

SPLITS = ("train", "validation", "test")


def _history(mode: str) -> int:
    if mode == "lora":
        return 0
    if mode == "upper":
        return encoder.UPPER_CONTEXT
    if mode == "full":
        return encoder.FULL_CONTEXT
    raise ValueError(f"Unknown training mode: {mode}")


def _frames(mode: str, width: int) -> tuple[int, int]:
    return (32, 128) if mode == "full" else (4, width)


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
    audio_start: int = 0


@dataclasses.dataclass(frozen=True)
class Targets:
    """Supply the remaining dense arrays; context never counts as a target."""

    width: int
    mode: str = "lora"

    def validate(self, example: Window) -> None:
        """Require one well-formed teacher row per 320 ms interval."""
        size = len(example.input_ids)
        history = _history(self.mode)
        actual = size + history + min(example.audio_start, 0)
        if (
            example.audio_start < -history
            or example.audio.shape != (actual, *_frames(self.mode, self.width))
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
        history = _history(self.mode)
        frames = _frames(self.mode, self.width)
        targets: contracts.HostBatch = {
            "audio": np.zeros(
                (*dims[:2], dims[2] + history, *frames), np.float32
            ),
            "logits": np.zeros((*dims, 8), np.float32),
            "labels": np.full(dims, -1, np.int32),
            "score": np.zeros(dims, np.bool_),
        }
        if history:
            targets["audio_start"] = np.zeros(dims[:2], np.int32)
        return targets

    def write(
        self,
        targets: contracts.HostBatch,
        slot: tuple[int, int],
        example: Window,
    ) -> None:
        """Place observation and target arrays without shifting a timestep."""
        length = len(example.input_ids)
        if "audio_start" in targets:
            targets["audio_start"][slot] = example.audio_start
        pad = max(0, -example.audio_start)
        targets["audio"][slot][pad : pad + len(example.audio)] = example.audio
        for field in ("logits", "labels"):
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
    mode: str = "lora",
) -> list[Window]:
    """Include up to context earlier intervals; score each interval once."""
    size = len(playing)
    history = _history(mode)
    if (
        steps < 1
        or context < 0
        or size < 1
        or playing.shape != (size,)
        or playing.dtype != np.bool_
        or audio.ndim != 3
        or audio.shape != (size, *_frames(mode, audio.shape[-1]))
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
                audio[max(0, left - history) : start + steps],
                logits[span],
                labels[span].astype(np.int32, copy=False),
                start - left,
                left - history,
            )
        )
    return result


def cache_splits(*, evaluation_only: bool, train_only: bool) -> tuple[str, ...]:
    """Keep supplementary training and independent test recordings separate."""
    if evaluation_only and train_only:
        raise ValueError("Conflicting cache policies")
    if train_only:
        return ("train",)
    return ("test",) if evaluation_only else SPLITS


def training_files(directory: Path) -> frozenset[str]:
    """Reject stray NPZs outside the single training split."""
    entries = frozenset(
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*.npz")
    )
    if any(Path(name).parent != Path("train") for name in entries):
        raise ValueError("Expected files only in train/")
    return entries


def inventory(
    directory: Path, *, evaluation_only: bool = False, train_only: bool = False
) -> dict[str, object]:
    """Check split membership only. Readers must verify bytes before use."""
    required = cache_splits(
        evaluation_only=evaluation_only, train_only=train_only
    )
    manifest = files.contained_file(directory, "manifest.json")
    hashes = json_io.object_map(
        json.loads(manifest.read_text(encoding="utf-8"))
    )
    expected = (
        training_files(directory)
        if train_only
        else frozenset(
            f"{split}/{path.name}"
            for split in SPLITS
            for path in (directory / split).glob("*.npz")
        )
    )
    if set(hashes) != expected:
        raise ValueError("Artifact file inventory mismatch")
    if {key.split("/")[0] for key in hashes} != set(required):
        raise ValueError("Missing sessions in a required split")
    return hashes


def verified_manifest(
    directory: Path, *, evaluation_only: bool = False, train_only: bool = False
) -> dict[str, object]:
    """Reject incomplete split inventories and tampered session bytes."""
    hashes = inventory(
        directory, evaluation_only=evaluation_only, train_only=train_only
    )
    files.verify(
        directory,
        (
            files.FileEntry(key, cast(str, value))
            for key, value in hashes.items()
        ),
    )
    return hashes


def session_keys(hashes: dict[str, object]) -> list[str]:
    """Keep a stable order with no session IDs repeated across splits."""
    keys = sorted(hashes)
    if len({Path(key).stem for key in keys}) != len(keys):
        raise ValueError("Session repeated across splits")
    return keys


def read_session(
    path: Path,
    steps: int,
    context: int,
    *,
    mode: str,
    source: io.BytesIO | None = None,
) -> list[Window]:
    """Decode one verified cache entry without crossing a recording seam."""
    with np.load(
        path if source is None else source, allow_pickle=False
    ) as archive:
        actual = archive["mode"].item() if "mode" in archive else "lora"
        if actual != mode:
            raise ValueError(f"Expected {mode} cache, got {actual}")
        playing = archive["playing"]
        labels = archive.get("labels", np.full(len(playing), -1, np.int32))
        return windows(
            path.stem,
            archive["audio"],
            playing,
            archive["logits"],
            labels,
            steps=steps,
            context=context,
            mode=mode,
        )


def read(
    directory: Path,
    steps: int,
    context: int,
    *,
    mode: str = "lora",
    evaluation_only: bool = False,
    splits: tuple[str, ...] | None = None,
) -> tuple[dict[str, list[Window]], str]:
    """Verify every session and decode only requested splits of a full cache.

    The digest covers the entire manifest. Mode and window checks apply to
    decoded sessions. Independent test caches require evaluation_only.
    """
    if splits is None:
        splits = cache_splits(evaluation_only=evaluation_only, train_only=False)
    elif (
        evaluation_only
        or not splits
        or len(set(splits)) != len(splits)
        or not set(splits).issubset(SPLITS)
    ):
        raise ValueError("Invalid split selection for cache")
    data: dict[str, list[Window]] = {}
    hashes = verified_manifest(directory, evaluation_only=evaluation_only)
    keys = session_keys(hashes)
    for split in splits:
        rows: list[Window] = []
        for key in keys:
            if key.startswith(split + "/"):
                rows.extend(
                    read_session(directory / key, steps, context, mode=mode)
                )
        data[split] = rows
    return data, json_io.digest(hashes)


def tiny(rows: int, *, mode: str = "lora") -> dict[str, list[Window]]:
    """Create independent synthetic sessions, including a partial final row."""
    rng = np.random.default_rng(543)
    data = {}
    for split in SPLITS:
        size = 2 * rows * 3 - 1 if split == "train" else 7
        labels = np.arange(size, dtype=np.int32) % 8
        data[split] = windows(
            split,
            rng.normal(size=(size, *_frames(mode, 8))).astype(np.float32),
            labels % 2 == 0,
            5 * np.eye(8, dtype=np.float32)[labels],
            labels,
            steps=3,
            context=1,
            mode=mode,
        )
    return data


def batches(
    rows: int,
    steps: int,
    width: int,
    microbatches: int = 1,
    *,
    mode: str = "lora",
) -> dense.DenseBatchStrategy[Window]:
    """Treat one binary playback token as one audio step for dense packing."""
    return dense.DenseBatchStrategy(
        contracts.BatchShape(microbatches, rows, steps, 0, 2),
        Targets(width, mode),
    )


def class_counts(windows_: Sequence[Window]) -> NDArray[np.int64]:
    """Accumulate supervision once per fresh frame, excluding context."""
    counts = np.zeros(8, dtype=np.int64)
    for window in windows_:
        labels = window.labels[window.context :]
        teacher = np.argmax(window.logits[window.context :], axis=-1)
        counts += np.bincount(
            np.where(labels < 0, teacher, labels), minlength=8
        )
    return counts


def class_weights(counts: NDArray[np.int64]) -> tuple[float, ...]:
    """Cap inverse square-root weighting at 3x the most common class."""
    return tuple(
        float(x) for x in np.minimum(3, np.sqrt(counts.max() / counts.clip(1)))
    )


def balancing(windows_: Sequence[Window]) -> tuple[float, ...]:
    """Use one set of weights for the entire training inventory."""
    return class_weights(class_counts(windows_))
