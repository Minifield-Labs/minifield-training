"""Handwritten conversation actions and six-way routing regression."""

import json
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer  # type: ignore[import-untyped]
from tokenizers import models
from tokenizers import pre_tokenizers

from examples.turn_detection import decisions
from examples.turn_detection import replay
from examples.turn_detection import train_model
from minifield_training.core import json_io


def test_actions() -> None:
    """Playback, tentative ends and confirmations can span several frames."""
    states = np.asarray(
        [0, 2, 4, 3, 3, 1, 5, 5, 6, 5, 7, 7, 7, 1, 5, 1, 7], np.int32
    )
    playing = np.arange(len(states)) < 5
    starts = np.isin(np.arange(len(states)), [0, 12])
    result = replay.actions(states, playing, starts)
    np.testing.assert_array_equal(
        result, [0, 2, 4, 3, 1, 1, 5, 0, 6, 5, 7, 0, 0, 1, 5, 6, 7]
    )
    assert not np.any((result == 7) & (states != 7))
    with pytest.raises(ValueError, match="complete conversations"):
        replay.actions(states, playing, ~starts)


def test_trace(tmp_path: Path) -> None:
    """Distinguish raw errors from simulated playback and dispatch."""
    path = tmp_path / "output.npz"
    np.savez(
        path,
        offsets=[0, 3, 6],
        sessions=["x", "y"],
        playing=[True, False, False, False, False, False],
        teacher_logits=np.eye(8)[[4, 1, 6, 1, 5, 7]],
        student_logits=np.eye(8)[[3, 1, 7, 7, 5, 7]],
    )
    result = replay.trace(path)
    assert result["actions"]["stopped_on_ack"] == 1
    assert result["actions"]["early_responses"] == 1
    assert result["actions"]["respond/missed"] == 1
    assert result["agreement"]["confirmed_end/extra"] == 2
    assert result["agreement"]["premature_end_steps"] == 2


def test_decoded_replay(tmp_path: Path) -> None:
    """A decoder can suppress a false end without changing raw logits."""
    logits = np.eye(8, dtype=np.float32)[[1, 7, 7]]
    path = tmp_path / "test.npz"
    np.savez(
        path,
        offsets=[0, 3],
        sessions=["mic"],
        playing=[False] * 3,
        teacher_logits=logits,
        student_logits=logits,
    )
    targets = tmp_path / "teacher-labels"
    hashes = {}
    for key in ("train/a.npz", "validation/b.npz", "test/mic.npz"):
        file = targets / key
        file.parent.mkdir(parents=True)
        np.savez(file, logits=logits, decoded=np.array([1, 5, 7], np.int32))
        hashes[key] = json_io.digest_file(file)
    (targets / "manifest.json").write_text(json.dumps(hashes), encoding="utf-8")
    assert replay.trace(path)["actions"]["early_responses"] == 0
    result = replay.trace(path, decoded=targets)
    assert result["actions"]["early_responses"] == 1
    assert result["actions"]["respond/missed"] == 1
    assert result["agreement"]["accuracy"] == 2 / 3


def test_decisions(tmp_path: Path) -> None:
    """Use a tiny real forward with one answer code per vocabulary entry."""
    rows = decisions.prompts()
    assert len({prompt for _, prompt in rows}) == 48
    assert all(
        sum(r == name for r, _ in rows) == 8 for name in decisions.ROUTES
    )
    assert all(p.endswith("<think></think>") for _, p in rows)
    assert '"prior_dialogue"' in rows[2][1]
    vocab = {name: i for i, name in enumerate(["[UNK]", *"ABCDEF"])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    cfg, _, weights = train_model.tiny()
    result = decisions.measure(tmp_path, cfg, weights)
    assert result["count"] == 48
    assert result["suite_sha256"] == decisions.suite_digest()
    assert result["expected"] == [r for r, _ in rows]
