"""Bind decoded reference states to an existing chronological test trace."""

from collections.abc import Mapping
import io
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import train_data


class Timeline(NamedTuple):
    """Raw teacher evidence in chronological session order."""

    sessions: NDArray[np.str_]
    offsets: NDArray[np.int64]
    teacher_logits: NDArray[np.float32]

    def validate(self, kind: str) -> None:
        """Require one unique name and one nonempty span per session."""
        sessions, offsets, logits = self
        if (
            sessions.ndim != 1
            or sessions.dtype.kind != "U"
            or not sessions.size
            or len(set(sessions.tolist())) != sessions.size
            or offsets.dtype.kind != "i"
            or offsets.shape != (sessions.size + 1,)
            or offsets[0] != 0
            or np.any(offsets[1:] <= offsets[:-1])
            or logits.shape != (offsets[-1], 8)
            or not np.isfinite(logits).all()
        ):
            raise ValueError(f"Invalid {kind} trace timeline")


class Predictions(NamedTuple):
    """Student and teacher predictions on the same recorded playback."""

    timeline: Timeline
    playing: NDArray[np.bool_]
    student: NDArray[np.float32]


type Labeled = tuple[Predictions, NDArray[np.int32]]


def predictions(data: Mapping[str, NDArray[Any]], kind: str) -> Predictions:
    """Read the shared fields, including traces without labels."""
    timeline = Timeline(
        data["sessions"], data["offsets"], data["teacher_logits"]
    )
    timeline.validate(kind)
    playing = data["playing"]
    student = data["student_logits"]
    if (
        playing.shape != (len(timeline.teacher_logits),)
        or playing.dtype != np.bool_
        or student.shape != timeline.teacher_logits.shape
        or not np.isfinite(student).all()
    ):
        raise ValueError(f"Invalid {kind} trace")
    return Predictions(timeline, playing, student)


def labeled(path: Path | io.BytesIO, kind: str) -> Labeled:
    """Require signed labels aligned with each prediction."""
    with np.load(path, allow_pickle=False) as data:
        trace = predictions(data, kind)
        labels = np.asarray(data["labels"])
    if labels.dtype.kind != "i" or labels.shape != trace.playing.shape:
        raise ValueError(f"Invalid {kind} trace")
    return trace, labels


def decoded(
    path: Path | Timeline, targets: Path, *, evaluation_only: bool
) -> NDArray[np.int32]:
    """Recover the decoded sequence without mixing recordings or timelines."""
    manifest = train_data.verified_manifest(
        targets, evaluation_only=evaluation_only
    )
    if isinstance(path, Timeline):
        timeline = path
    else:
        with np.load(path, allow_pickle=False) as trace:
            timeline = Timeline(
                trace["sessions"], trace["offsets"], trace["teacher_logits"]
            )
    timeline.validate("teacher")
    sessions, offsets, logits = timeline
    keys = [f"test/{session}.npz" for session in sessions.tolist()]
    if set(keys) != {k for k in manifest if k.startswith("test/")}:
        raise ValueError("Decoded test inventory differs from trace")
    result = np.empty(len(logits), np.int32)
    for i, key in enumerate(keys):
        span = slice(int(offsets[i]), int(offsets[i + 1]))
        with np.load(targets / key, allow_pickle=False) as recording:
            values = np.asarray(recording["decoded"])
            if (
                values.dtype.kind != "i"
                or values.shape != result[span].shape
                or np.any((values < 0) | (values > 7))
                or not np.array_equal(recording["logits"], logits[span])
            ):
                raise ValueError(f"Decoded teacher mismatch for {key}")
            result[span] = values
    return result
