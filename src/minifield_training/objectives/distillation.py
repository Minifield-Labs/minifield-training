"""Categorical teacher supervision with optional human annotations."""

import math

import jax
import jax.numpy as jnp


def categorical_kl(
    teacher: jax.Array,
    student: jax.Array,
    *,
    temperature: float = 1.0,
    allowed: jax.Array | None = None,
) -> jax.Array:
    """Return FP32 KL(teacher || student) times T² along the class axis.

    Input logits have shape [..., classes]. A fully masked row contributes
    zero. Only the student receives gradients.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    divergence = unscaled_kl(
        teacher, student, temperature=temperature, allowed=allowed
    )
    return divergence * temperature**2


def unscaled_kl(
    teacher: jax.Array,
    student: jax.Array,
    *,
    temperature: float,
    allowed: jax.Array | None,
) -> jax.Array:
    """Soften logits at a positive temperature, leaving T² to the caller."""
    if (
        teacher.ndim < 1
        or not teacher.shape[-1]
        or student.shape != teacher.shape
        or allowed is not None
        and allowed.shape != teacher.shape
    ):
        raise ValueError("Expected matching class logits and mask")

    def log_probs(logits: jax.Array) -> jax.Array:
        scaled = logits.astype(jnp.float32) / temperature
        if allowed is not None:
            scaled = jnp.where(allowed, scaled, -1e30)
        return jax.nn.log_softmax(scaled, axis=-1)

    target = jax.lax.stop_gradient(log_probs(teacher))
    divergence = jnp.exp(target) * (target - log_probs(student))
    if allowed is not None:
        divergence = jnp.where(allowed, divergence, 0)
    return jnp.sum(divergence, axis=-1)


def terms(
    teacher: jax.Array,
    student: jax.Array,
    labels: jax.Array,
    weights: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Sum weighted KL plus one NLL per annotation, returning total mass.

    Labels and nonnegative weights have shape [...]. A label of -1 omits
    the hard target. A zero weight omits both targets. Invalid supervision
    rejects the logical update through a nonfinite loss.
    """
    if (
        student.shape != teacher.shape
        or labels.shape != teacher.shape[:-1]
        or weights.shape != labels.shape
        or not jnp.issubdtype(labels.dtype, jnp.signedinteger)
    ):
        raise ValueError("Expected one integer label and weight per decision")
    active = weights != 0
    teacher = jnp.where(active[..., None], teacher, 0)
    student = jnp.where(active[..., None], student, 0)
    labels = jnp.where(active, labels, -1)
    divergence = categorical_kl(teacher, student)
    log_probs = jax.nn.log_softmax(student.astype(jnp.float32), -1)
    hard = jnp.take_along_axis(
        log_probs, jnp.maximum(labels, 0)[..., None], axis=-1
    )[..., 0]
    annotated = labels >= 0
    mass = weights.astype(jnp.float32)
    invalid = (mass < 0) | (labels < -1) | (labels >= teacher.shape[-1])
    loss = divergence - jnp.where(annotated, hard, 0)
    return (
        jnp.sum(jnp.where(invalid, jnp.nan, mass * loss)),
        jnp.sum(mass * (1 + annotated.astype(jnp.float32))),
    )
