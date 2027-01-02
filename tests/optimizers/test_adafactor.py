"""Numerical checks for low-memory full training."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from minifield_training.optimizers import adafactor


def test_stochastic_round_has_unbiased_sub_ulp_updates() -> None:
    """A quarter-ULP update should advance about one in four coordinates."""
    x = jnp.full((65536,), 1 + 1 / 512, dtype=jnp.float32)
    key = jax.random.key(23)
    for sign in (1.0, -1.0):
        y = adafactor.stochastic_round(x * sign, key)
        assert y.dtype == jnp.bfloat16
        host = np.asarray(y, np.float32) * sign
        np.testing.assert_array_equal(np.unique(host), [1.0, 1 + 1 / 128])
        assert abs(host.mean() - (1 + 1 / 512)) < 0.0001


def test_fp32_mode_preserves_small_steps() -> None:
    """A tiny dense update moves a master even when BF16 rounds to one."""
    state = adafactor.initialize({"w": jnp.ones((2,), jnp.float32)}, fp32=True)
    step = jnp.asarray(2.0**-20)
    state = adafactor.advance(
        state, {"w": jnp.array([-3.0, 2.0], jnp.bfloat16)}, 0, step, 10
    )
    np.testing.assert_array_equal(
        state.params["w"], [1 + 2.0**-20, 1 - 2.0**-20]
    )
    assert state.params["w"].dtype == jnp.float32
    np.testing.assert_array_equal(
        state.params["w"].astype(jnp.bfloat16), [1, 1]
    )


def test_rounding_uses_independent_blocks() -> None:
    """Large leaves should use independent RNG streams across blocks."""
    x = jnp.full((2, 1 << 20), 1 + 1 / 256, dtype=jnp.float32)
    y = adafactor.stochastic_round(x, jax.random.key(7))
    assert not np.array_equal(y[0], y[1])


def test_factored_update_matches_first_step() -> None:
    """Check the first update and a second asymmetric factored moment."""
    matrix = jnp.zeros((2, 16, 32), dtype=jnp.bfloat16)
    bias = jnp.zeros((2,), dtype=jnp.bfloat16)
    state = adafactor.initialize({"matrix": matrix, "bias": bias})
    gradient = jnp.broadcast_to(
        jnp.array([1.0, -2.0])[:, None, None], matrix.shape
    )
    after = adafactor.advance(
        state,
        {"matrix": gradient, "bias": jnp.array([-3.0, 4.0])},
        0,
        jnp.float32(0.125),
        9,
    )
    assert after.rows["matrix"].shape == (2, 16)
    assert after.columns["matrix"].shape == (2, 32)
    np.testing.assert_array_equal(after.rows["matrix"][:, 0], [1.0, 4.0])
    np.testing.assert_array_equal(after.columns["matrix"][:, 0], [1.0, 4.0])
    np.testing.assert_array_equal(after.rows["bias"], [9.0, 16.0])
    np.testing.assert_array_equal(
        after.params["matrix"][:, 0, 0].astype(float), [-0.125, 0.125]
    )
    np.testing.assert_array_equal(
        after.params["bias"].astype(float), [0.125, -0.125]
    )
    ramp = np.arange(1024).reshape(2, 16, 32) % 13 - 6
    second = adafactor.advance(
        after,
        {"matrix": jnp.asarray(ramp, jnp.float32), "bias": jnp.zeros(2)},
        1,
        jnp.float32(0.125),
        9,
    )
    fraction = 2**-0.8
    prior = np.array([1, 4])[:, None, None]
    dense = prior + fraction * (ramp**2 - prior)
    for moments, axis in ((second.rows, 2), (second.columns, 1)):
        np.testing.assert_allclose(
            moments["matrix"], dense.mean(axis), rtol=2e-7
        )


def test_nonfinite_gradient_aborts() -> None:
    """A rejected update must never return checkpointable state."""
    state = adafactor.initialize({"x": jnp.ones((1,), jnp.bfloat16)})
    with pytest.raises(FloatingPointError):
        adafactor.advance(
            state, {"x": jnp.array([jnp.nan])}, 0, jnp.float32(1e-5), 1
        )
