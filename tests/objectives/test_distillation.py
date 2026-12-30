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
    for scale in (0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="label weight"):
            distillation.terms(
                logits, logits, jnp.array([1]), jnp.ones(1), label_weight=scale
            )
    for label, weight in ((-2, 1), (2, 1), (0, -1)):
        loss, _ = distillation.terms(
            logits, logits, jnp.asarray([label]), jnp.asarray([weight])
        )
        assert math.isnan(float(loss))


def test_human_weight_keeps_teacher_and_padding_independent() -> None:
    """Check the normalized gradient against one teacher plus 6 hard targets."""
    reference = jnp.array([[math.log(3), 0.0], [0, 0], [0, 0]])

    def objective(values: jax.Array) -> tuple[jax.Array, jax.Array]:
        total, mass = distillation.terms(
            reference,
            values,
            jnp.array([1, -1, 0]),
            jnp.array([2, 3, 0]),
            label_weight=6,
        )
        return total / mass, mass

    (loss, mass), grad = jax.jit(jax.value_and_grad(objective, has_aux=True))(
        jnp.zeros_like(reference)
    )
    kl = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    assert float(mass) == 17
    np.testing.assert_allclose(
        loss, (2 * kl + 12 * math.log(2)) / 17, rtol=1e-6
    )
    np.testing.assert_allclose(
        grad, np.array([[5.5 / 17, -5.5 / 17], [0, 0], [0, 0]]), atol=1e-7
    )


def test_zero_mass_ignores_poison_before_softmax_and_gather() -> None:
    """Mask padded logits and labels even during reverse-mode autodiff."""
    teacher = jnp.asarray([[0.0, 0.0], [jnp.nan, jnp.inf]])
    student = jnp.asarray([[0.0, 0.0], [jnp.inf, jnp.nan]])
    labels = jnp.asarray([1, 42])

    def objective(values: jax.Array) -> tuple[jax.Array, jax.Array]:
        return distillation.terms(teacher, values, labels, jnp.asarray([1, 0]))

    (loss, mass), gradient = jax.value_and_grad(objective, has_aux=True)(
        student
    )
    np.testing.assert_allclose(loss, math.log(2), rtol=1e-6)
    np.testing.assert_array_equal(gradient, [[0.5, -0.5], [0, 0]])
    assert float(mass) == 2
    assert not bool(jnp.isfinite(objective(student.at[0, 0].set(jnp.nan))[0]))
