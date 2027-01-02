"""Masked multitask loss and native decisions for one screen."""

import jax
import jax.numpy as jnp
import optax  # type: ignore[import-untyped]

from examples.skycua import policy
from minifield_training.kernels import types


def _mean(values: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.sum(jnp.where(mask, values, 0.0)) / jnp.maximum(1, mask.sum())


def _ce(scores: jax.Array, labels: jax.Array, mask: jax.Array) -> jax.Array:
    values = optax.softmax_cross_entropy_with_integer_labels(
        scores, jnp.maximum(labels, 0)
    )
    return _mean(values, mask & (labels >= 0))


def _cell(index: jax.Array, grid: jax.Array) -> jax.Array:
    """Convert row-major patch indices into XY cells."""
    return jnp.stack([index % grid[0], index // grid[0]], axis=-1)


def _geometry(
    scores: types.DeviceBatch, index: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Gather local XY refinements at either target or predicted patches."""
    rows = jnp.arange(index.shape[0])
    start = scores["geometry"][rows, index[:, 0]]
    end = scores["geometry"][rows, index[:, 1]]
    offsets = jax.nn.sigmoid(jnp.stack([start[:, :2], end[:, 2:4]], axis=1))
    return offsets, start[:, 4:]


def _spatial(
    scores: types.DeviceBatch, labels: types.DeviceBatch, grid: jax.Array
) -> types.DeviceBatch:
    targets = jnp.stack([labels["point"], labels["end"]], axis=1)
    active = labels["valid"][:, None] & (targets[..., 0] >= 0)
    scaled = jnp.maximum(targets, 0) * grid
    cell = jnp.minimum(scaled.astype(jnp.int32), grid - 1)
    index = cell[..., 1] * grid[0] + cell[..., 0]
    offsets, box = _geometry(scores, index)
    offset_loss = jnp.abs(offsets - (scaled - cell)).mean(axis=-1)
    low, high = jnp.split(labels["box"], 2, axis=-1)
    size = jnp.maximum(high - low, 1e-5)
    shift = jnp.clip(((low + high) * 0.5 - targets[:, 0]) / size, -5, 5)
    expected = jnp.concatenate([shift, jnp.log(size * grid)], axis=1)
    box_loss = jnp.abs(box - expected).mean(axis=-1)
    predicted = scores["patch"][:, 0].argmax(-1)
    return {
        "patch": _ce(scores["patch"], index, active),
        "offset": _mean(offset_loss, active),
        "box": _mean(box_loss, active[:, 0] & (low[:, 0] >= 0)),
        "patch_hit": _mean(predicted == index[:, 0], active[:, 0]),
    }


def loss(
    scores: types.DeviceBatch, labels: types.DeviceBatch, grid: jax.Array
) -> tuple[jax.Array, types.DeviceBatch]:
    """Normalize each loss over its applicable real rows."""
    valid = labels["valid"]
    terms = {
        name: _ce(scores[name], labels[name], valid)
        for name in policy.CATEGORIES
    }
    terms.update(_spatial(scores, labels, grid))
    flags = labels["flags"]
    terms["flags"] = _mean(
        optax.sigmoid_binary_cross_entropy(
            scores["flags"], jnp.maximum(flags, 0)
        ),
        valid[:, None] & (flags >= 0),
    )
    terms["span"] = _ce(scores["span"], labels["span"], valid[:, None])
    terms["action_hit"] = _mean(
        scores["action"].argmax(-1) == labels["action"], valid
    )
    params = sum(
        terms[k] for k in ("key", "direction", "amount", "flags", "span")
    )
    total = (
        terms["action"]
        + terms["patch"]
        + 2 * terms["offset"]
        + terms["box"]
        + 0.25 * (params + terms["handoff"])
    )
    total = total * valid.astype(jnp.float32).mean()
    return total, {**terms, "loss": total}


def decode(scores: types.DeviceBatch, grid: jax.Array) -> types.DeviceBatch:
    """Return normalized XY, xyxy, inclusive token spans and action codes."""
    index = scores["patch"].argmax(-1)
    offsets, box = _geometry(scores, index)
    point = (_cell(index, grid) + offsets) / grid
    size = jnp.exp(jnp.clip(box[:, 2:], -5.0, 5.0)) / grid
    center = point[:, 0] + box[:, :2] * size
    bounds = jnp.concatenate([center - 0.5 * size, center + 0.5 * size], axis=1)
    return {
        **{name: scores[name].argmax(-1) for name in policy.CATEGORIES},
        "flags": (scores["flags"] >= 0).astype(jnp.int32),
        "point": point[:, 0],
        "end": point[:, 1],
        "box": jnp.clip(bounds, 0.0, 1.0),
        "span": scores["span"].argmax(-1),
        "action_probability": jax.nn.softmax(scores["action"]).max(-1),
        "patch_probability": jax.nn.softmax(scores["patch"][:, 0]).max(-1),
    }
