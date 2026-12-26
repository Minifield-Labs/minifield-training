"""Paired validation changes on synthetic, chronologically aligned traces."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from examples.turn_detection import validation

_REFERENCE = [1, 7, 1, 7, 1, 7]
_CANDIDATE = [1, 1, 3, 7, 3, 7]


def _write(path: Path, codes: list[int], change: str = "") -> Path:
    sessions = np.array(["first", "second"])
    offsets = np.array([0, 4, 6])
    playing = np.array([False, False, True, False, True, False])
    labels = np.full(6, -1, np.int32)
    teacher = np.eye(8, dtype=np.float32)[[1, 1, 3, 7, 1, 7]]
    student = np.eye(8, dtype=np.float32)[codes]
    if change == "sessions":
        sessions = sessions[::-1]
    elif change == "offsets":
        offsets[1] = 3
    elif change == "playing":
        playing[1] = True
    elif change == "labels":
        labels[1] = 3
    elif change == "teacher":
        teacher[3, 7] = 2.0
    elif change == "invalid":
        student[0, 1] = np.nan
    np.savez(
        path,
        sessions=sessions,
        offsets=offsets,
        playing=playing,
        labels=labels,
        teacher_logits=teacher,
        student_logits=student,
    )
    return path


def test_paired_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One extra hit overall hides a new false positive in another chat."""
    reference = _write(tmp_path / "validation-00000001.npz", _REFERENCE)
    trial = _write(tmp_path / "validation-00000002.npz", _CANDIDATE)
    repeat = _write(tmp_path / "validation-00000003.npz", _REFERENCE)
    output = tmp_path / "paired.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validation",
            "--reference",
            str(reference),
            "--candidate",
            str(trial),
            "--candidate",
            str(repeat),
            "--output",
            str(output),
        ],
    )
    validation.main()
    data = json.loads(output.read_bytes())
    assert data["target"] == "teacher_argmax"
    assert data["reference"]["agreement"]["accuracy"] == pytest.approx(4 / 6)
    first, unchanged = data["candidates"]
    metrics = first["agreement"]
    assert metrics["take_turn/support"] == 1
    assert metrics["take_turn/precision"] == 0.5
    assert metrics["take_turn/recall"] == 1
    assert metrics["take_turn/f1"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx((0.8 + 2 / 3 + 1) / 3)
    assert first["delta"]["agreement"]["accuracy"] == pytest.approx(1 / 6)
    assert first["delta"]["actions"]["early_responses"] == -1
    chats = first["conversations"]
    assert chats["first"]["states"]["take_turn"]["recovered"] == 1
    assert chats["second"]["states"]["take_turn"]["added_fp"] == 1
    assert chats["second"]["states"]["speaking"]["lost"] == 1
    assert chats["first"]["states"]["confirmed_end"]["removed_fp"] == 1
    assert unchanged["delta"]["agreement"]["macro_f1"] == 0


@pytest.mark.parametrize(
    "change", ["sessions", "offsets", "playing", "labels", "teacher", "invalid"]
)
def test_reject_mismatch(tmp_path: Path, change: str) -> None:
    """Reject even a changed target logit with the same winning class."""
    reference = _write(tmp_path / "base-validation.npz", _REFERENCE)
    trial = _write(tmp_path / "validation-00000001.npz", _CANDIDATE, change)
    with pytest.raises(ValueError, match="validation"):
        validation.compare(reference, [trial])


def test_reject_test_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even a well-formed held-out trace must stay unread."""
    read = Path.read_bytes

    def guarded(path: Path) -> bytes:
        assert path != test
        return read(path)

    validation_path = _write(tmp_path / "base-validation.npz", _REFERENCE)
    test = _write(tmp_path / "adapted-test.npz", _CANDIDATE)
    monkeypatch.setattr(Path, "read_bytes", guarded)
    for left, right in ((validation_path, test), (test, validation_path)):
        with pytest.raises(ValueError, match="Expected a validation"):
            validation.compare(left, [right])
