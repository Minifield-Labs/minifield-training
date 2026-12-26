"""Handwritten conversation actions and six-way routing regression."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from tokenizers import Tokenizer  # type: ignore[import-untyped]
from tokenizers import models
from tokenizers import normalizers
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
    trace = replay.load(path)
    path.unlink()
    assert replay.trace(trace)["actions"]["early_responses"] == 0
    result = replay.trace(trace, decoded=targets)
    assert result["actions"]["early_responses"] == 1
    assert result["actions"]["respond/missed"] == 1
    assert result["actions"]["respond/one_step_early"] == 1
    assert result["actions"]["early_responses/eager_end"] == 1
    assert result["agreement"]["accuracy"] == 2 / 3


def test_trace_action_timing(tmp_path: Path) -> None:
    """Run the four actions early, late and exactly on time."""
    path = tmp_path / "timing.npz"
    first = [3, 5, 6, 7, 0]
    second = [0, 3, 5, 6, 7]
    np.savez(
        path,
        sessions=["early", "late", "exact"],
        offsets=[0, 5, 10, 15],
        playing=[True, True, False, False, False] * 3,
        teacher_logits=np.eye(8)[second + first + first],
        student_logits=np.eye(8)[first + second + first],
    )
    result = replay.trace(path)["actions"]
    for action in ("stop", "prepare", "discard", "respond"):
        assert result[f"{action}/matched"] == 1
        assert result[f"{action}/missed"] == 2
        assert result[f"{action}/extra"] == 2
        assert result[f"{action}/one_step_early"] == 1
        assert result[f"{action}/one_step_late"] == 1
    for action in ("wait", "listen", "continue", "ignore"):
        assert f"{action}/one_step_early" not in result
        assert f"{action}/one_step_late" not in result


def test_nearest_response_is_consumed_once() -> None:
    """Prefer an earlier student tie and process teacher events in order."""
    outer = np.asarray([1, 7, 1, 7], np.int32)
    middle = np.asarray([1, 1, 7, 0], np.int32)
    playing = np.zeros(4, bool)
    starts = np.arange(4) == 0
    tied = replay.compare(middle, outer, playing, starts)
    assert tied["respond/one_step_early"] == 1
    assert tied["respond/one_step_late"] == 0
    shared = replay.compare(outer, middle, playing, starts)
    assert shared["respond/one_step_early"] == 0
    assert shared["respond/one_step_late"] == 1


def test_stop_cannot_cross_conversations() -> None:
    """A stop at the next session start cannot repair a missed stop."""
    first = np.asarray([3, 0], np.int32)
    last = first[::-1]
    flags = np.ones(2, bool)
    for left, right in ((first, last), (last, first)):
        result = replay.compare(left, right, flags, flags)
        assert result["stop/missed"] == result["stop/extra"] == 1
        assert result["stop/one_step_early"] == 0
        assert result["stop/one_step_late"] == 0


def test_premature_responses_by_teacher_state() -> None:
    """Count only dispatched responses against each premature state."""
    codes = [1, 3, 3, 5, 5, 5, 6, 6, 6, 6, 0, 2, 4, 7]
    teacher = np.asarray([[1, s, s] for s in codes], np.int32).ravel()
    student = np.asarray([1, 7, 7] * len(codes), np.int32)
    result = replay.compare(
        teacher,
        student,
        np.zeros(len(teacher), bool),
        np.arange(len(teacher)) % 3 == 0,
    )
    assert result["early_responses"] == 10
    assert result["early_responses/speaking"] == 1
    assert result["early_responses/take_turn"] == 2
    assert result["early_responses/eager_end"] == 3
    assert result["early_responses/resumed"] == 4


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
    tokenizer.normalizer = normalizers.Sequence(
        [
            normalizers.Replace(rows[0][1], "C B"),
            normalizers.Replace(rows[1][1], "D C F"),
        ]
    )
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    cfg, _, weights = train_model.tiny()
    weights = {k: jnp.zeros_like(v) for k, v in weights.items()}
    weights["model.language_model.embedding_norm.weight"] = jnp.ones(cfg.hidden)
    table = jnp.eye(cfg.vocab, cfg.hidden)
    weights["model.language_model.embed_tokens.weight"] = table.at[0].set(
        table[1]
    )
    result = decisions.measure(tmp_path, cfg, weights)
    assert result["predicted"] == ["weather", "worker"] + ["talk"] * 46
    assert result["correct"] == 6
    assert result["count"] == 48
    assert result["suite_sha256"] == (
        "7bcfc952ed6885e8e958e740c2a68280ccdb93ba9b3cc4ddcd207f63b5842e85"
    )
    assert result["expected"] == [r for r, _ in rows]
