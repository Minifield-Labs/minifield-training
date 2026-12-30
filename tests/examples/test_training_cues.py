"""Admission and privacy checks for the human training annotations."""

import json
from pathlib import Path
from unittest import mock

import pytest

from examples.turn_detection import challenge_sample
from examples.turn_detection import extra_corpora
from examples.turn_detection import training_cues


def test_only_retained_pairs() -> None:
    """Exclude higher ranked holdouts and reject an inconsistent training ID."""
    digest = challenge_sample.digest("kept")
    key = "turn-" + digest[:24]
    row = {"item": "kept"}
    session = {"session_hash": digest, "split": "train", "source": "turn"}
    raw = {
        "training_only": True,
        "revisions": extra_corpora.REVISIONS,
        "sessions": {key: session},
    }
    summary = {
        "revision": extra_corpora.REVISIONS["turn"],
        "ranking": [{"item": "held"}, row],
    }
    assert list(training_cues.selected(raw, summary)) == [(key, row)]
    session["split"] = "test"
    with pytest.raises(ValueError, match="membership"):
        list(training_cues.selected(raw, summary))


def test_discard_words_keep_ambiguity(tmp_path: Path) -> None:
    """Check channel order, masked labels and both aggregate counts."""
    sources = [tmp_path / "first", tmp_path / "second"]
    for path, kind in zip(
        sources,
        ("Floor-taking Competitive Interruption", "Unknown"),
        strict=True,
    ):
        path.write_text(f"1\n00:00:00,120 --> 00:00:00,420\n[{kind}] private\n")
    hub = mock.Mock()
    hub.get.side_effect = sources * 2
    row = {"item": "pair", "interruptions": 1, "backchannels": 0}
    with mock.patch("time.sleep"):
        pair = training_cues.read_pair(hub, row)
        assert pair[0]["spans"][0][2] == "Floor-taking Competitive Interruption"
        assert pair[1]["spans"] == [[120, 420, ""]]
        assert "private" not in json.dumps(pair)
        with pytest.raises(ValueError, match="counts"):
            training_cues.read_pair(hub, {**row, "backchannels": 1})
