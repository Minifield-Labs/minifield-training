"""Causality of answer slots and independent event-level checks."""

import jax.numpy as jnp
import numpy as np

from examples.turn_detection import evaluate
from examples.turn_detection import train_model


def test_prediction_cannot_see_later_audio_or_teacher() -> None:
    """Output position k is an answer after interval k and before k+1."""
    cfg, layout, base = train_model.tiny()
    batch = {
        "audio": jnp.ones((1, 3, 4, 8)),
        "input_ids": jnp.asarray([[0, 1, 0]]),
    }
    before = train_model.forward(cfg, layout, base, {}, batch)
    batch["input_ids"] = jnp.asarray([[0, 1, 1]])
    batch["audio"] = batch["audio"].at[0, 2, :, 0].set(10)
    batch["logits"] = jnp.full((1, 3, 8), jnp.nan)
    after = train_model.forward(cfg, layout, base, {}, batch)
    assert before.shape == (1, 3, 8)
    np.testing.assert_allclose(before[:, :-1], after[:, :-1], atol=1e-6)
    assert not np.allclose(before[:, -1], after[:, -1])


def test_event_scoring_resets_at_session_boundaries() -> None:
    """Two adjacent interruptions count separately across conversations."""
    metrics = evaluate.compare(
        np.asarray([4, 3, 3, 6, -1], dtype=np.int32),
        np.asarray([3, 3, 3, 7, 1], dtype=np.int32),
        np.asarray([1, 1, 1, 0, 0], dtype=np.bool_),
        np.asarray([1, 0, 1, 0, 0], dtype=np.bool_),
    )
    assert metrics["steps"] == 4
    assert metrics["accuracy"] == 0.5
    assert metrics["ack_as_interrupt"] == 1
    assert metrics["take_turn/matched"] == 1
    assert metrics["take_turn/extra"] == 1
    assert metrics["take_turn/missed"] == 1
    assert metrics["take_turn/f1"] == 0.8
    assert metrics["premature_end_steps"] == 1
    assert metrics["resumed/missed"] == 1
