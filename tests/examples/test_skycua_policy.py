"""Synthetic gradient and geometry checks for the SkyCUA policy."""

import jax
import jax.numpy as jnp
import numpy as np

from examples.skycua import learn
from examples.skycua import objective
from examples.skycua import policy
from minifield_training.kernels import types
from minifield_training.models.d1_omni import text


def test_point_and_box_at_edges() -> None:
    """Keep normalized endpoints and XY order on a non-square screen."""
    scores = {
        name: jnp.zeros((1, size)) for name, size in policy.CATEGORIES.items()
    }
    scores["flags"] = jnp.ones((1, 3))
    scores["span"] = jnp.zeros((1, 2, 3))
    scores["geometry"] = jnp.zeros((1, 6, 8))
    scores["patch"] = jax.nn.one_hot(jnp.array([[5, 0]]), 6) * 10
    grid = jnp.array([3, 2])
    result = objective.decode(scores, grid)
    np.testing.assert_allclose(result["point"], [[5 / 6, 3 / 4]])
    np.testing.assert_allclose(result["end"], [[1 / 6, 1 / 4]])
    np.testing.assert_allclose(result["box"], [[2 / 3, 0.5, 1, 1]])
    labels = dict(result, valid=jnp.array([True]), point=jnp.ones((1, 2)))
    _, logs = objective.loss(scores, labels, grid)
    assert logs["patch_hit"] == 1
    assert logs["patch"] < 0.001


def test_gradient_masks_and_causality() -> None:
    """Train a small full path while ignoring prompt padding and dummy rows."""
    cfg = text.Config(
        hidden=16,
        heads=2,
        kv_heads=1,
        intermediate=24,
        vocab=12,
        layers=("conv", "full_attention"),
        taps=3,
    )
    rng = np.random.default_rng(32)
    base = {
        name: jnp.asarray(
            rng.normal(float("norm.weight" in name), 0.14, shape), jnp.float32
        )
        for name, shape in text.shapes(cfg).items()
    }
    params = policy.init(cfg, jax.random.key(4), rank=2, depth=8)
    images = jnp.asarray(rng.normal(size=(2, 6, 16)), jnp.float32)
    ids = jnp.array([[1, 2, 0, 0], [1, 2, 3, 4]])
    lengths = jnp.array([2, 4])
    frame = policy.Layout((1, 3), (4,), (5, 6))

    def predict(
        weights: types.Parameters, tokens: jax.Array
    ) -> types.DeviceBatch:
        return policy.forward(
            cfg, frame, base, weights, images, tokens, lengths, 4
        )

    labels = {
        "valid": jnp.array([True, False]),
        "action": jnp.array([0, 1]),
        "handoff": jnp.array([0, 1]),
        "point": jnp.array([[0.5, 0.75], [0.2, 0.5]]),
        "box": jnp.array([[0.4, 0.65, 0.6, 0.85], [-1] * 4]),
        "end": -jnp.ones((2, 2)),
        "span": jnp.array([[0, 1], [1, 3]]),
        "flags": -jnp.ones((2, 3), jnp.int32),
        **{k: jnp.array([-1, 0]) for k in ("direction", "amount", "key")},
    }

    def loss(weights: types.Parameters, tokens: jax.Array) -> jax.Array:
        return objective.loss(
            predict(weights, tokens), labels, jnp.array([3, 2])
        )[0]

    update = jax.jit(jax.value_and_grad(loss))
    value, grads = update(params, ids)
    other, _ = update(params, ids.at[:, 2:].set(9))
    np.testing.assert_array_equal(value, other)
    assert all(np.isfinite(np.asarray(g)).all() for g in grads.values())
    for key in ("pointer", "visual", "geometry", "action", "copy"):
        assert np.any(np.asarray(grads[key]))
    assert any(
        np.any(np.asarray(g)) for k, g in grads.items() if k.endswith("lora_B")
    )
    for key in ("direction", "amount", "key", "flags"):
        assert not np.any(np.asarray(grads[key]))

    model = learn.Learner(cfg, frame, learn.Recipe(rank=2), 30)
    state = {"params": params, "opt": model.tx.init(params)}
    batch = dict(
        labels, ids=ids, lengths=lengths, images=images, grid=jnp.array([3, 2])
    )
    state, log = model.train(state, base, batch)
    assert float(log["grad"]) > 0
    state, _ = model.train(state, base, batch)
    result = model.predict(state["params"], base, batch)
    assert np.isfinite(np.asarray(result["point"])).all()
