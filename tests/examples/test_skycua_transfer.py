"""Independent checks of the native D1 weight transfer."""

import jax.numpy as jnp
import numpy as np
import pytest

from examples.skycua import decisions
from examples.skycua import transfer
from minifield_training.models.d1_omni import text
from minifield_training.models.d1_omni import vision


def test_native_decisions() -> None:
    """Measure a lost binary answer and an ordinal decision by label."""
    row = {
        "state": "The switch is on.",
        "labels": ["no", "yes"],
        "expected": "yes",
        "question": {"type": "noul"},
    }
    assert decisions.request(row) == (
        "The switch is on.",
        {"item": {"type": "noul"}},
    )
    yes = decisions.score(row, {"type": "noul", "noul": 0.75})
    no = decisions.score(row, {"type": "noul", "noul": 0.25})
    assert yes["correct"] and not no["correct"]
    reference = {"revision": decisions.REVISION, "tiers": {"easy": [yes]}}
    assert decisions.changes({"easy": [no]}, reference)["easy"] == {
        "gained": 0,
        "lost": 1,
        "flips": 1,
        "mean_total_variation": 0.5,
    }
    ordinal = {
        "question": {"type": "score"},
        "labels": ["0", "1", "2"],
        "expected": 2,
    }
    result = decisions.score(
        ordinal,
        {"type": "score", "probabilities": {"2": 0.7, "0": 0.1, "1": 0.2}},
    )
    assert result["correct"] and result["prediction"] == 2
    with pytest.raises(ValueError, match="probabilities"):
        decisions.score(row, {"type": "noul", "noul": np.nan})


def test_release_layout_and_residual() -> None:
    """Recover all distinct layers and apply a known rank-one update."""
    cfg = text.Config(hidden=8, heads=2, kv_heads=1, intermediate=16, vocab=12)
    tower = vision.Config(
        hidden=8, heads=2, kv_heads=1, intermediate=16, projector=16, output=8
    )
    names = text.shapes(cfg)
    values = {
        k: jnp.full(size, float(i + 1))
        for i, (k, size) in enumerate((names | vision.shapes(tower)).items())
    }
    packed = text.pack(cfg, {k: values[k] for k in names}) | vision.pack(values)
    restored = transfer.unpack(packed, cfg, tower)
    assert restored.keys() == values.keys()
    for k, v in restored.items():
        np.testing.assert_array_equal(v, values[k])
    targets = text.lora_shapes(cfg)
    assert len(targets) == 70
    weights = {k: restored[k].copy() for k in targets}
    factors = {}
    for name, (rows, cols) in targets.items():
        stem = name.removesuffix(".weight")
        factors[stem + ".lora_A"] = jnp.arange(cols, dtype=jnp.float32)[None]
        factors[stem + ".lora_B"] = jnp.arange(rows, dtype=jnp.float32)[:, None]
    assert transfer.fold(weights, factors, 1, cfg) == 70
    for k, w in weights.items():
        update = np.multiply.outer(np.arange(w.shape[0]), np.arange(w.shape[1]))
        np.testing.assert_array_equal(w, restored[k] + 2 * update)


def test_visible_update() -> None:
    """Only one of two changed FP32 values should affect BF16 inference."""
    original = np.ones(4, np.float32)
    learned = np.array([1, 1 + 1 / 1024, 1 - 1 / 16, 1], np.float32)
    movement = transfer.Movement()
    movement.replace(original, learned)
    result = movement.result()
    np.testing.assert_array_equal(original, [1, 1, 1 - 1 / 16, 1])
    assert result["changed"] == 2 and result["visible"] == 1
    np.testing.assert_allclose(
        result["relative_l2"], np.hypot(1 / 1024, 1 / 16) / 2
    )
