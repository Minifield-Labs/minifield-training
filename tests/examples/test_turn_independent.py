"""Analytical examples of source isolation and paired conversation bootstrap."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from examples.turn_detection import independent
from examples.turn_detection import teacher_trace
from minifield_training.artifacts import files
from minifield_training.core import json_io


def _example(path: Path, **overrides: Any) -> Path:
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
    ("change", "reason"),
    (
        ({"sessions": [f"train{i}" for i in range(6)]}, "external recording"),
        ({"sessions": [f"turn-{i:024x}" for i in range(6)]}, "perspectives"),
        ({"sessions": ["train"] * 6}, "timeline"),
        ({"labels": np.full(24, 3)}, "outside the turn corpus"),
        ({"labels": [0] + [-1] * 23}, "Invalid external trace"),
        ({"labels": np.full(24, -1.0)}, "Invalid external trace"),
        ({"playing": np.zeros(24, bool)}, "Invalid external trace"),
        ({"playing": np.ones(24, int)}, "Invalid external trace"),
        ({"offsets": np.arange(7, dtype=float) * 4}, "timeline"),
        ({"offsets": [0, 3, 8, 12, 16, 20, 24]}, "perspectives"),
        ({"teacher_logits": np.full((24, 8), np.nan)}, "timeline"),
    ),
)
def test_reject_contamination(
    tmp_path: Path, change: dict[str, object], reason: str
) -> None:
    """Reject ordinary runs, invalid pairs, false labels and malformed data."""
    path = _example(tmp_path / "test.npz", **change)
    with pytest.raises(ValueError, match=reason):
        independent.measure(path)


def _targets(path: Path, targets: Path, *, issue: str = "") -> None:
    hashes = {}
    with np.load(path, allow_pickle=False) as trace:
        reference = np.asarray(trace["teacher_logits"])
        for i, name in enumerate(np.asarray(trace["sessions"]).tolist()):
            if issue == "inventory" and i == 0:
                continue
            key = f"test/{name}.npz"
            (targets / key).parent.mkdir(parents=True, exist_ok=True)
            decoded: np.typing.NDArray[np.int32] = np.full(4, i, np.int32)
            logits = reference[i * 4 : i * 4 + 4]
            if issue == "logits":
                logits = logits + 1
            elif issue == "shape":
                decoded = decoded[:, None]
            elif issue == "range":
                decoded[2] = 8
            np.savez(
                targets / key,
                logits=logits,
                decoded=decoded.astype(float) if issue == "float" else decoded,
            )
            hashes[key] = json_io.digest_file(targets / key)
    files.write_json(targets / "manifest.json", hashes)


def test_decoded_alignment(tmp_path: Path) -> None:
    """Read in trace order and score both references on identical cues."""
    path = _example(tmp_path / "test.npz")
    targets = tmp_path / "teacher-labels"
    _targets(path, targets)
    actual = teacher_trace.decoded(path, targets, evaluation_only=True)
    np.testing.assert_array_equal(actual, np.repeat(np.arange(6), 4))
    assert actual.dtype == np.int32
    raw = independent.measure(path)["corpora"]["turn"]["annotated"]
    adjusted = independent.measure(path, decoded=targets)
    events = adjusted["corpora"]["turn"]["annotated"]
    assert events["student"] == raw["student"]
    assert events["teacher"] != raw["teacher"]
    assert events["paired"]["teacher"] == 0.25
    assert events["paired"]["student"] == 0.5
    assert events["paired"]["student_minus_teacher"] == 0.25
    assert events["steps"] == raw["steps"]


def test_reuse_validated_trace(tmp_path: Path) -> None:
    """Score both references from one snapshot and still check target bytes."""
    path = _example(tmp_path / "test.npz")
    targets = tmp_path / "teacher-labels"
    _targets(path, targets)
    trace = independent.load(path)
    path.unlink()
    raw = independent.measure(trace)
    decoded = independent.measure(trace, decoded=targets)
    assert raw["corpora"]["turn"]["annotated"]["paired"]["teacher"] == 0.5
    assert decoded["corpora"]["turn"]["annotated"]["paired"]["teacher"] == 0.25
    target = targets / "test" / ("turn-" + "a" * 24 + ".npz")
    np.savez(target, logits=np.eye(8)[[3, 0, 4, 1]], decoded=[1, 0, 0, 0])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        independent.measure(trace, decoded=targets)


def test_decoded_full_inventory(tmp_path: Path) -> None:
    """Read exactly the held-out subset of a three-split target cache."""
    path = _example(tmp_path / "test.npz")
    targets = tmp_path / "labels"
    _targets(path, targets)
    manifest = targets / "manifest.json"
    hashes = json.loads(manifest.read_bytes())
    for split in ("train", "validation"):
        key = f"{split}/other.npz"
        (targets / split).mkdir()
        np.savez(targets / key, dummy=np.arange(1))
        hashes[key] = json_io.digest_file(targets / key)
    files.write_json(manifest, hashes)
    with pytest.raises(ValueError, match="required split"):
        teacher_trace.decoded(path, targets, evaluation_only=True)
    actual = teacher_trace.decoded(path, targets, evaluation_only=False)
    np.testing.assert_array_equal(actual, np.repeat(np.arange(6), 4))
    target = targets / "test" / ("turn-" + "a" * 24 + ".npz")
    np.savez(target, logits=np.eye(8)[[3, 0, 4, 1]], decoded=[1, 0, 0, 0])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        teacher_trace.decoded(path, targets, evaluation_only=False)


@pytest.mark.parametrize(
    "issue", ["inventory", "logits", "shape", "range", "float"]
)
def test_invalid_decoded(tmp_path: Path, issue: str) -> None:
    """Reject a mismatched session set, shifted raw scores or invalid codes."""
    path = _example(tmp_path / "test.npz")
    targets = tmp_path / "labels"
    _targets(path, targets, issue=issue)
    with pytest.raises(ValueError, match="Decoded"):
        independent.measure(path, decoded=targets)
