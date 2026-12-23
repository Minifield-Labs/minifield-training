"""Blind packet isolation, missing coverage and matched raw event rates."""

import csv
import json
from pathlib import Path
import wave

import numpy as np
import pytest

from examples.turn_detection import adjudicate


def _fixture(root: Path) -> tuple[Path, Path]:
    raw = root / "raw"
    (raw / "test").mkdir(parents=True)
    playing = np.asarray([True, True, False, False, False])
    np.savez(
        raw / "test/a.npz",
        pcm=np.zeros(5 * 5120 + 240, np.float32),
        playing=playing,
        labels=np.full(5, 7),
    )
    session = {"split": "test", "steps": 5, "playing_steps": {"a": 2}}
    (raw / "manifest.json").write_text(
        json.dumps({"sessions": {"a": session}}), encoding="utf-8"
    )
    directory = root / "packet"
    adjudicate.packet(raw, directory)
    trace = root / "adapted-test.npz"
    np.savez(
        trace,
        sessions=np.array(["a"]),
        offsets=np.array([0, 5]),
        playing=playing,
        labels=np.full(5, 7),
        teacher_logits=np.eye(8)[[3, 3, 7, 7, 7]],
        student_logits=np.eye(8)[[4, 3, 6, 7, 7]],
    )
    return directory, trace


def test_blind_packet_ignores_labels_and_scores_only_reviewed_rows(
    tmp_path: Path,
) -> None:
    """With 4 reviewed rows, preserve a gap and report missing states."""
    directory, trace = _fixture(tmp_path)
    review = directory / "review"
    with wave.open(str(review / "clip-0001.wav"), "rb") as clip:
        assert clip.getnchannels() == 1
        assert clip.getnframes() == 5 * 5120 + 240
    sheet = review / "labels.csv"
    with sheet.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[1] == ["clip-0001.wav", "0", "1", "1", ""]
    assert rows[3] == ["clip-0001.wav", "640", "0", "1", ""]
    empty = adjudicate.score(
        directory, trace, reviewer="fixture", source="synthetic"
    )
    assert empty["labelled_steps"] == 0
    assert empty["teacher"] == empty["student"] == {}
    labels = ["acknowledge", "take_turn", "resumed", "", "confirmed_end"]
    for row, label in zip(rows[1:], labels, strict=True):
        row[-1] = label
    with sheet.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)
    result = adjudicate.score(
        directory, trace, reviewer="fixture", source="synthetic"
    )
    assert result["declared_source"] == "synthetic"
    assert result["labelled_steps"] == 4
    assert result["requested_steps"] == 5
    assert result["missing_states"] == [
        "silent",
        "speaking",
        "third_party",
        "eager_end",
    ]
    teacher, student = result["teacher"], result["student"]
    assert isinstance(teacher, dict) and isinstance(student, dict)
    assert teacher["missed_interrupt_rate"] == 1
    assert teacher["ack_as_interrupt_rate"] == 1
    assert teacher["premature_end_rate"] == 0.5
    assert student["missed_interrupt_rate"] == 0
    assert student["resumption_recall"] == 1
    assert student["raw"]["confirmed_end/matched"] == 0


def test_review_rejects_misalignment(tmp_path: Path) -> None:
    """The held-out playback history and CSV timestamps must both match."""
    directory, trace = _fixture(tmp_path)
    sheet = directory / "review/labels.csv"
    sheet.write_text(
        sheet.read_text(encoding="utf-8").replace(",320,", ",321,"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="timeline changed"):
        adjudicate.score(
            directory, trace, reviewer="fixture", source="synthetic"
        )
    np.savez(
        trace,
        sessions=np.array(["a"]),
        offsets=np.array([0, 5]),
        playing=np.zeros(5, np.bool_),
    )
    with pytest.raises(ValueError, match="trace does not match"):
        adjudicate.score(
            directory, trace, reviewer="fixture", source="synthetic"
        )


def test_reverse_cache_supplies_second_channel(tmp_path: Path) -> None:
    """The other raw perspective supplies aligned playback samples."""
    _fixture(tmp_path)
    raw = tmp_path / "raw"
    path = raw / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["sessions"]["a"]["playing_steps"]["a--1"] = 0
    path.write_text(json.dumps(manifest), encoding="utf-8")
    np.savez(
        raw / "test/a--1.npz",
        pcm=np.zeros(5 * 5120 + 240, np.float32),
        playing=np.zeros(5, np.bool_),
    )
    directory = tmp_path / "both"
    adjudicate.packet(raw, directory)
    with wave.open(str(directory / "review/clip-0002.wav"), "rb") as clip:
        assert clip.getnchannels() == 2
        assert clip.getnframes() == 5 * 5120 + 240
