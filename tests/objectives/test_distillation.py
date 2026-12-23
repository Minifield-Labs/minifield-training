"""Independent loss and gradient checks for masked categorical supervision."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from minifield_training.objectives import distillation


def test_mixed_targets_and_weights() -> None:
    """Two weighted teachers, one hard target and one padded decision."""
    teacher = jnp.asarray([[[0, math.log(3)], [0, 0], [10, -3]]])
    student = jnp.zeros_like(teacher, dtype=jnp.bfloat16)
    labels = jnp.asarray([[-1, 1, -1]])
    weights = jnp.asarray([[2, 1, 0]])
    loss, mass = distillation.terms(teacher, student, labels, weights)
    divergence = 0.25 * math.log(0.5) + 0.75 * math.log(1.5)
    assert loss.dtype == mass.dtype == jnp.float32
    np.testing.assert_allclose(loss, 2 * divergence + math.log(2), rtol=1e-6)
    assert float(mass) == 4

    def objective(reference: jax.Array, prediction: jax.Array) -> jax.Array:
        return distillation.terms(reference, prediction, labels, weights)[0]

    frozen, gradient = jax.grad(objective, argnums=(0, 1))(teacher, student)
    np.testing.assert_array_equal(frozen, 0)
    np.testing.assert_array_equal(
        np.asarray(gradient, np.float32), [[[0.5, -0.5], [0.5, -0.5], [0, 0]]]
    )


def test_invalid_targets_cannot_broadcast_or_wrap() -> None:
    """Invalid labels cannot silently select the last valid class."""
    logits = jnp.ones((1, 2))
    with pytest.raises(ValueError):
        distillation.categorical_kl(logits, logits[0])
    with pytest.raises(ValueError):
        distillation.categorical_kl(logits, logits, temperature=0)
    for label, weight in ((-2, 1), (2, 1), (0, -1)):
        loss, _ = distillation.terms(
            logits, logits, jnp.asarray([label]), jnp.asarray([weight])
        )
        assert math.isnan(float(loss))
