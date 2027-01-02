"""Synthetic split checks for the four SkyCUA phases."""

import json
from pathlib import Path

import pytest

from examples.skycua import corpus
from examples.skycua import records


def _line(digit: str, **fields: object) -> str:
    digest = digit * 64
    row = {
        "instruction": "Private task",
        "source": "alpha",
        "platform": "desktop",
        "image_size": [800, 600],
        "image_sha256": digest,
        "image_path": "media://" + digest,
        "image_paths": ["media://" + digest],
        "grounding": True,
        "action": {"kind": "click", "x": 0, "y": 999},
        **fields,
    }
    return json.dumps(row) + "\n"


def test_global_holdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Remove shared targets once while preserving valid repeated records."""
    monkeypatch.setattr(
        corpus,
        "_EXPECTED",
        {
            "validation": dict.fromkeys(records.STAGES, 1),
            "train": dict.fromkeys(records.STAGES, 6),
        },
    )
    rows = (
        _line("d")
        + _line("e", episode_id="shared")
        + _line("d", trajectory_id="shared")
        + _line("e", episode_id="shared", source="beta")
        + _line("f", episode_id="")
        + _line("f", image_paths=["media://" + "d" * 64, "media://" + "f" * 64])
    )
    for stage, digit in zip(records.STAGES, "abcd", strict=True):
        folder = tmp_path / stage
        folder.mkdir()
        (folder / "validation.jsonl").write_text(
            _line(digit, episode_id="shared" if digit == "d" else None)
        )
        (folder / "train.jsonl").write_text(rows)
    data = corpus.read(tmp_path)
    assert [r.image for r in data.train["grounding"]] == [d * 64 for d in "eff"]
    assert data.validation["collaboration"][0].image == "d" * 64
    out = capsys.readouterr().out
    assert "Private task" not in out
    assert "UNIQUE_IMAGES validation 4 train 2" in out
    report = json.loads(out.splitlines()[4].removeprefix("CORPUS "))
    assert report["excluded"] == {"image": 1, "episode": 1, "both": 1}
    assert report["kept"] == report["point"] == report["present"] == 3
    assert report["unique_images"] == 2


def test_invalid_rows_are_anonymous(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Name the failing file and row without exposing its payload."""
    folder = tmp_path / "grounding"
    folder.mkdir()
    (folder / "validation.jsonl").write_text(
        _line("a") + _line("b", image_path="private") + "invalid private JSON"
    )
    with pytest.raises(ValueError, match="validation.jsonl:2 Invalid current"):
        corpus.read(tmp_path)
    report = capsys.readouterr().out
    assert "private" not in report.lower()
    audit = json.loads(report.removeprefix("CORPUS "))
    assert audit["bad_refs"] == 1
    assert audit["invalid"] == 2
    assert audit["first_bad_line"]["Invalid JSON object"] == 3


def test_partial_validation_split(tmp_path: Path) -> None:
    """Reject a syntactically complete, truncated label file."""
    folder = tmp_path / "grounding"
    folder.mkdir()
    (folder / "validation.jsonl").write_text(_line("a"))
    with pytest.raises(ValueError, match="expected 1045 rows, got 1"):
        corpus.read(tmp_path)
