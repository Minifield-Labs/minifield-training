"""Independent masked averages and rotary pairs for causal sequences."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from minifield_training.kernels import attention
from minifield_training.kernels import rotary


def test_window_preserves_inclusive_boundary_and_key_mask() -> None:
    """Equal scores yield a moving mean and exact per-key derivatives."""
    query = jnp.zeros((3, 4, 2, 1))
    key = jnp.zeros((3, 4, 1, 1))
    mask = jnp.array([[1, 0, 1, 1], [1, 0, 0, 1], [0, 0, 0, 0]])

    def mean(values: jax.Array) -> jax.Array:
        return attention.causal_attention(
            query,
            key,
            values[..., None, None],
            mask,
            backend="dense",
            window=2,
        )[:, :, 1, 0]

    values = jnp.array([[3.0, 1000.0, 1.0, 9.0]] * 3)
    np.testing.assert_array_equal(
        jax.jit(mean)(values), [[3, 3, 1, 5], [3, 3, 0, 9], [0, 0, 0, 0]]
    )
    gradient = jax.grad(lambda x: mean(x).sum())(values)
    np.testing.assert_array_equal(
        gradient, [[2, 0, 1.5, 0.5], [2, 0, 0, 1], [0, 0, 0, 0]]
    )
    with pytest.raises(ValueError, match="positive"):
        attention.dense_causal_attention(query, key, key, mask, window=0)
    with pytest.raises(ValueError, match="dense"):
        attention.causal_attention(
            query, key, key, mask, window=1, backend="splash"
        )


def test_partial_rotation_keeps_full_head_frequency_spacing() -> None:
    """Check two complex numbers rotated by 1 and 0.5 radians."""
    values = jnp.arange(8, dtype=jnp.float32).reshape(1, 1, 1, 8)
    result = rotary.apply_rotary(
        values,
        rope_theta=16.0,
        head_dim=8,
        positions=jnp.array([1]),
        pairs=2,
        accumulate_fp32=True,
    )
    rotated = np.array([4j, 1 + 5j]) * np.exp(1j * np.array([1, 0.5]))
    expected = np.r_[rotated.real, 2, 3, rotated.imag, 6, 7]
    np.testing.assert_allclose(result.ravel(), expected, rtol=1e-6)
