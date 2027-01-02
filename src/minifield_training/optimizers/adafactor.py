"""Low-memory Adafactor with FP32 updates and BF16 or FP32 storage."""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from minifield_training.kernels import types

VERSION = "minifield.adafactor-sr/1"


class State(NamedTuple):
    """Masters, row or dense moments, and optional column moments."""

    params: types.Parameters
    rows: types.Parameters
    columns: types.Parameters


def initialize(params: types.Parameters, *, fp32: bool = False) -> State:
    """Factor the last two dimensions of sufficiently large matrices."""
    dtype = jnp.float32 if fp32 else jnp.bfloat16
    if not params or any(x.dtype != dtype for x in params.values()):
        name = "FP32" if fp32 else "BF16"
        raise ValueError(f"Expected nonempty {name} parameter tree")
    rows = {}
    columns = {}
    for name, x in params.items():
        shape = x.shape
        if x.ndim >= 2 and min(shape[-2:]) >= 16:
            columns[name] = jnp.zeros((*shape[:-2], shape[-1]), jnp.float32)
            shape = shape[:-1]
        rows[name] = jnp.zeros(shape, jnp.float32)
    return State(params, rows, columns)


def stochastic_round(x: jax.Array, key: jax.Array) -> jax.Array:
    """Round to either adjacent BF16 value according to the discarded bits."""
    if x.dtype != jnp.float32:
        raise ValueError("Expected FP32 update")
    # The vocabulary alone has 262M coordinates. Bound RNG scratch even
    # if XLA materializes both 32-bit Threefry counters and output arrays.
    block = 1 << 20
    if x.size > block and x.size % block == 0:

        def chunk(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
            values, index = pair
            return stochastic_round(values, jax.random.fold_in(key, index))

        parts = (x.reshape(-1, block), jnp.arange(x.size // block))
        return jnp.asarray(jax.lax.map(chunk, parts)).reshape(x.shape)
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
    noise = jax.random.bits(key, x.shape, dtype=jnp.uint32) & jnp.uint32(65535)
    high = ((bits + noise) >> 16).astype(jnp.uint16)
    return jax.lax.bitcast_convert_type(high, jnp.bfloat16)


@functools.partial(jax.jit, donate_argnums=(0,))
def _leaf(
    current: tuple[jax.Array, jax.Array, jax.Array | None],
    grad: jax.Array,
    step: jax.Array,
    rate: jax.Array,
    key: jax.Array,
    index: int,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array]:
    """Update one shape at a time to cap compiler and scratch memory."""
    param, row, col = current
    g = grad.astype(jnp.float32)
    square = g * g + 1e-30
    fraction = (step.astype(jnp.float32) + 1) ** -0.8
    if col is None:
        row = (1 - fraction) * row + fraction * square
        direction = g * jax.lax.rsqrt(row)
        axes = tuple(range(g.ndim))
    else:
        row = (1 - fraction) * row + fraction * square.mean(axis=-1)
        col = (1 - fraction) * col + fraction * square.mean(axis=-2)
        left = jax.lax.rsqrt(row / row.mean(axis=-1, keepdims=True))
        direction = g * left[..., :, None] * jax.lax.rsqrt(col[..., None, :])
        axes = (-2, -1)
    rms = jnp.sqrt(jnp.mean(direction**2, axis=axes, keepdims=True))
    candidate = param.astype(jnp.float32) - rate * direction / jnp.maximum(
        1.0, rms
    )
    updated = (
        candidate
        if param.dtype == jnp.float32
        else stochastic_round(candidate, jax.random.fold_in(key, index))
    )
    valid = (
        jnp.isfinite(candidate).all()
        & jnp.isfinite(updated).all()
        & jnp.isfinite(row).all()
    )
    if col is not None:
        valid &= jnp.isfinite(col).all()
    return updated, row, col, valid


def advance(
    current: State,
    gradients: types.Parameters,
    step: int,
    rate: jax.Array,
    seed: int,
    *,
    consume_gradients: bool = False,
) -> State:
    """Consume donated state or abort the run before publishing any result."""
    if current.params.keys() != gradients.keys() or any(
        g.shape != current.params[k].shape for k, g in gradients.items()
    ):
        raise ValueError("Gradient inventory mismatch")
    key = jax.random.fold_in(jax.random.key(seed), step)
    count = jnp.asarray(step, jnp.int32)
    output = State({}, {}, {})
    checks = []
    ordered = enumerate(sorted(current.params))
    for index, name in sorted(
        ordered, key=lambda pair: gradients[pair[1]].size
    ):
        leaf = (
            current.params[name],
            current.rows[name],
            current.columns.get(name),
        )
        value, row, col, valid = _leaf(
            leaf, gradients[name], count, rate, key, index
        )
        if consume_gradients:
            del gradients[name]
        checks.append(valid)
        output.params[name] = value
        output.rows[name] = row
        if col is not None:
            output.columns[name] = col
    if not np.all(jax.device_get(checks)):
        raise FloatingPointError(
            "Non-finite Adafactor update, restore checkpoint"
        )
    return output
