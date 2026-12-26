"""Low-rank updates for dense projections in [output, input] layout."""

from collections.abc import Mapping, Set

import jax
import jax.numpy as jnp

from minifield_training.kernels import linear
from minifield_training.kernels import types


def init(
    shapes: Mapping[str, tuple[int, ...]],
    key: jax.Array,
    rank: int = 32,
    *,
    selected: Set[str] | None = None,
) -> types.Parameters:
    """Initialize selected FP32 factors using the full sorted seed order."""
    if rank < 1:
        raise ValueError("LoRA rank must be positive")
    if selected is not None and (unknown := selected - shapes.keys()):
        raise ValueError(f"Unknown LoRA targets: {sorted(unknown)}")
    adapters: types.Parameters = {}
    for index, name in enumerate(sorted(shapes)):
        if not name.endswith(".weight") or len(shapes[name]) != 2:
            raise ValueError(f"Expected a matrix ending in .weight: {name}")
        if selected is not None and name not in selected:
            continue
        output, width = shapes[name]
        stem = name.removesuffix(".weight")
        bound = width**-0.5
        adapters[stem + ".lora_A"] = jax.random.uniform(
            jax.random.fold_in(key, index),
            (rank, width),
            dtype=jnp.float32,
            minval=-bound,
            maxval=bound,
        )
        adapters[stem + ".lora_B"] = jnp.zeros((output, rank), jnp.float32)
    return adapters


def project(
    x: jax.Array,
    weights: Mapping[str, jax.Array],
    adapters: Mapping[str, jax.Array],
    name: str,
    *,
    alpha: float = 64.0,
) -> jax.Array:
    """Project with W and an optional (alpha / rank) BA residual."""
    base = linear.full_linear(x, weights[name])
    stem = name.removesuffix(".weight")
    if stem + ".lora_A" not in adapters and stem + ".lora_B" not in adapters:
        return base
    down = adapters[stem + ".lora_A"]
    up = adapters[stem + ".lora_B"]
    update = linear.full_linear(linear.full_linear(x, down), up)
    return base + update * (alpha / down.shape[0])
