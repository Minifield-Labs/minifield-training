"""Analytical examples of source isolation and paired conversation bootstrap."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from examples.turn_detection import independent


def _example(path: Path, **overrides: Any) -> Path:
    # Interleave two conversations and put an unlabelled corpus in the middle.
    names = ["turn-" + "a" * 24, "turn-" + "b" * 24, "processed-" + "c" * 24]
    sessions = names + [x + "--1" for x in names]
    truth = [3, -1, 4, -1]
    labels = (truth + truth + [-1] * 4) * 2
    teacher = [3, 0, 4, 1, 0, 0, 1, 1, 1, 1, 1, 1] * 2
    student = [4, 0, 3, 1, 3, 0, 4, 1, 1, 1, 1, 1] * 2
    sample: dict[str, Any] = {
        "sessions": sessions,
        "offsets": np.arange(7) * 4,
        "playing": np.ones(24, bool),
        "labels": labels,
        "teacher_logits": np.eye(8)[teacher],
        "student_logits": np.eye(8)[student],
    }
    np.savez(path, **(sample | overrides))
    return path


def test_matched_conversations(tmp_path: Path) -> None:
    """Resample both directions together despite non-adjacent storage."""
    path = _example(tmp_path / "test.npz")
    result = independent.measure(path)
    assert json.loads(
        json.dumps(result, allow_nan=False)
    ) == independent.measure(path)
    a = result["corpora"]["turn"]
    assert (a["conversations"], a["perspectives"], a["steps"]) == (2, 4, 16)
    assert a["agreement"]["accuracy"] == 0.5
    assert a["agreement_ci95"]["accuracy"] == [0.5, 0.5]
    events = a["annotated"]
    assert events["steps"] == 8
    assert events["teacher"]["acknowledge"] == {
        "take_turn": 0,
        "acknowledge": 2,
        "other": 2,
    }
    assert events["student"]["take_turn"] == {
        "take_turn": 2,
        "acknowledge": 2,
        "other": 0,
    }
    assert events["student"]["acknowledge"]["take_turn"] == 2
    p = events["paired"]
    assert p["teacher_only"] == p["student_only"] == 4
    assert p["both_correct"] == p["neither"] == 0
    assert p["teacher"] == p["student"] == 0.5
    assert p["student_minus_teacher"] == 0
    assert p["student_minus_teacher_ci95"] == [-1, 1]
    assert events["recall"]["take_turn"]["steps"] == 4
    b = result["corpora"]["processed"]
    assert b["annotated"] is None
    assert b["agreement"]["accuracy"] == 1
    assert b["agreement_ci95"]["accuracy"] is None


def test_near_empty_annotations(tmp_path: Path) -> None:
    """One contributing pair has a point score and no fabricated interval."""
    labels = np.full(24, -1, np.int32)
    labels[[0, 12]] = 3
    logits = np.eye(8)[np.zeros(24, int)]
    logits[0] = np.eye(8)[3]
    path = _example(
        tmp_path / "test.npz",
        labels=labels,
        teacher_logits=logits,
        student_logits=logits,
    )
    events = independent.measure(path)["corpora"]["turn"]["annotated"]
    p = events["paired"]
    assert p["both_correct"] == p["neither"] == 1
    assert p["conversations"] == 1 and p["student_ci95"] is None
    assert events["recall"]["acknowledge"]["teacher"] is None


@pytest.mark.parametrize(
    "change",
    (
        {"sessions": ["train"] * 6},
        {"sessions": ["turn-" + str(i) * 24 for i in range(6)]},
        {"labels": np.full(24, 3)},
        {"labels": np.zeros(24)},
        {"playing": np.zeros(24, bool)},
        {"playing": np.ones(24, int)},
        {"offsets": np.arange(7, dtype=float) * 4},
        {"offsets": [0, 3, 8, 12, 16, 20, 24]},
        {"teacher_logits": np.full((24, 8), np.nan)},
    ),
)
def test_reject_contamination(
    tmp_path: Path, change: dict[str, object]
) -> None:
    """Reject ordinary runs, invalid pairs, false labels and malformed data."""
    with pytest.raises(ValueError):
        independent.measure(_example(tmp_path / "test.npz", **change))
