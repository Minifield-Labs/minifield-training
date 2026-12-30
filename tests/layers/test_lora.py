"""Analytical checks for low-rank projection values and gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from minifield_training.kernels import types
from minifield_training.layers import lora


def test_initial_adapters_match_the_base() -> None:
    """The zero output matrix makes the first update an exact identity."""
    weights = {"map.weight": jnp.eye(3)}
    params = lora.init({"map.weight": (3, 3)}, jax.random.key(9), 2)
    assert params["map.lora_A"].shape == (2, 3)
    assert params["map.lora_B"].shape == (3, 2)
    for dtype in (jnp.float32, jnp.bfloat16):
        values = jnp.arange(6, dtype=dtype).reshape(2, 3)
        actual = lora.project(values, weights, params, "map.weight")
        assert actual.dtype == dtype
        np.testing.assert_array_equal(actual, values)
    del params["map.lora_A"]
    with pytest.raises(KeyError):
        lora.project(values, weights, params, "map.weight")
    with pytest.raises(ValueError, match="positive"):
        lora.init({"map.weight": (3, 3)}, jax.random.key(0), 0)


def test_selection_preserves_inventory_seed() -> None:
    """The second sorted projection keeps index 1 when selected alone."""
    shapes = {"z.weight": (3, 4), "a.weight": (2, 3)}
    key = jax.random.key(4)
    params = lora.init(shapes, key, 2, selected={"z.weight"})
    expected = jax.random.uniform(
        jax.random.fold_in(key, 1),
        (2, 4),
        dtype=jnp.float32,
        minval=-0.5,
        maxval=0.5,
    )
    assert set(params) == {"z.lora_A", "z.lora_B"}
    np.testing.assert_array_equal(params["z.lora_A"], expected)
    np.testing.assert_array_equal(params["z.lora_B"], np.zeros((3, 2)))
    assert not lora.init(shapes, key, selected=set())
    with pytest.raises(ValueError, match="missing"):
        lora.init(shapes, key, selected={"z.weight", "missing.weight"})


def test_projected_gradients() -> None:
    """Compare against a rank-two update with explicit matrix products."""
    x = jnp.array([[2.0, 3.0]])
    weights = {"map.weight": jnp.array([[1.0, -2.0]])}
    params = {
        "map.lora_A": jnp.array([[2.0, 0.0], [1.0, 1.0]]),
        "map.lora_B": jnp.array([[3.0, 4.0]]),
    }

    def objective(adapters: types.Parameters) -> jax.Array:
        return lora.project(x, weights, adapters, "map.weight", alpha=4.0).sum()

    total, gradients = jax.jit(jax.value_and_grad(objective))(params)
    assert total == -4 + 2 * (4 * 3 + 5 * 4)
    np.testing.assert_array_equal(gradients["map.lora_A"], [[12, 18], [16, 24]])
    np.testing.assert_array_equal(gradients["map.lora_B"], [[8, 10]])
