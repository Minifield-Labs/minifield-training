"""Replay causal predictions against recorded playback without side effects."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import evaluate
from examples.turn_detection import teacher_trace

ACTIONS = (
    "wait",
    "listen",
    "ignore",
    "stop",
    "continue",
    "prepare",
    "discard",
    "respond",
)


def actions(
    states: NDArray[np.int32],
    playing: NDArray[np.bool_],
    starts: NDArray[np.bool_],
) -> NDArray[np.int32]:
    """Count one response per active turn, one stop per playback segment."""
    if (
        states.ndim != 1
        or not states.size
        or not (playing.shape == starts.shape == states.shape)
        or not starts[0]
        or np.any((states < 0) | (states > 7))
    ):
        raise ValueError("Expected complete conversations with 8-state codes")
    output = np.zeros_like(states)
    draft = active = stopped = False
    for i, state in enumerate(states):
        if starts[i]:
            draft = active = stopped = False
        if not playing[i]:
            stopped = False
        if state == 2:
            output[i] = 2
        elif state == 4:
            if playing[i] and not stopped:
                output[i] = 4
                active = draft = False
        elif state in (1, 3, 6):
            active = True
            if state == 3 and playing[i] and not stopped:
                output[i] = 3
                stopped = True
            else:
                output[i] = 6 if draft else 1
            draft = False
        elif state == 5 and active and not draft:
            output[i] = 5
            draft = True
        elif state == 7 and active:
            output[i] = 7
            draft = active = False
    return output


def compare(
    teacher: NDArray[np.int32],
    student: NDArray[np.int32],
    playing: NDArray[np.bool_],
    starts: NDArray[np.bool_],
) -> dict[str, float]:
    """Compare event timing after the same stateful rules for both models."""
    left = actions(teacher, playing, starts)
    right = actions(student, playing, starts)
    result = {"action_accuracy": float(np.mean(left == right))}
    for index, name in enumerate(ACTIONS):
        wanted = left == index
        got = right == index
        result[f"{name}/matched"] = float(np.sum(got & wanted))
        result[f"{name}/missed"] = float(np.sum(~got & wanted))
        result[f"{name}/extra"] = float(np.sum(got & ~wanted))
    result["early_responses"] = float(
        np.sum((right == 7) & np.isin(teacher, [1, 3, 5, 6]))
    )
    result["stopped_on_ack"] = float(np.sum((right == 3) & (teacher == 4)))
    return result


def trace(
    path: Path, *, decoded: Path | None = None
) -> dict[str, dict[str, float]]:
    """Compare a student with the raw or decoded held-out teacher stream."""
    with np.load(path, allow_pickle=False) as data:
        offsets = np.asarray(data["offsets"])
        sessions = data["sessions"]
        playing = data["playing"]
        teacher = data["teacher_logits"]
        student = data["student_logits"]
        if (
            offsets.shape != (len(sessions) + 1,)
            or len(set(sessions.tolist())) != len(sessions)
            or not np.issubdtype(offsets.dtype, np.signedinteger)
            or playing.ndim != 1
            or playing.dtype != np.bool_
            or offsets[0] != 0
            or offsets[-1] != len(playing)
            or np.any(np.diff(offsets) <= 0)
            or teacher.shape != (len(playing), 8)
            or student.shape != teacher.shape
            or not np.isfinite(teacher).all()
            or not np.isfinite(student).all()
        ):
            raise ValueError("Invalid replay trace")
        starts = np.zeros(len(playing), dtype=np.bool_)
        starts[offsets[:-1]] = True
        target = (
            teacher.argmax(-1).astype(np.int32)
            if decoded is None
            else teacher_trace.decoded(path, decoded, evaluation_only=False)
        )
        output = student.argmax(-1).astype(np.int32)
        return {
            "agreement": evaluate.compare(target, output, playing, starts),
            "actions": compare(target, output, playing, starts),
        }
