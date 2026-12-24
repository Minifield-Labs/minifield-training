"""Bind decoded reference states to an existing chronological test trace."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import train_data


def decoded(
    path: Path, targets: Path, *, evaluation_only: bool
) -> NDArray[np.int32]:
    """Recover the decoded sequence without mixing recordings or timelines."""
    manifest = train_data.verified_manifest(
        targets, evaluation_only=evaluation_only
    )
    with np.load(path, allow_pickle=False) as trace:
        sessions = np.asarray(trace["sessions"])
        offsets = np.asarray(trace["offsets"])
        logits = np.asarray(trace["teacher_logits"])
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
        raise ValueError("Invalid teacher trace timeline")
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
