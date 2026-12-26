"""Unscaled rotary embeddings with split-half rotation."""

import jax
import jax.numpy as jnp


def apply_rotary(
    x: jax.Array,
    *,
    rope_theta: float,
    head_dim: int,
    positions: jax.Array | None = None,
    pairs: int | None = None,
    accumulate_fp32: bool = False,
) -> jax.Array:
    """Rotate the leading ``pairs`` of each split head, or every pair."""
    if positions is None:
        positions = jnp.arange(x.shape[1], dtype=jnp.int32)
    position_array = jnp.asarray(positions, dtype=jnp.float32)
    if position_array.ndim == 0:
        position_array = jnp.full(
            (x.shape[0], x.shape[1]), position_array, dtype=jnp.float32
        )
    elif position_array.ndim == 1:
        position_array = jnp.broadcast_to(
            position_array[None, :], (x.shape[0], x.shape[1])
        )
    elif position_array.ndim != 2:
        raise ValueError("RoPE positions must be scalar, [T], or [B, T]")
    if position_array.shape != x.shape[:2]:
        raise ValueError("RoPE positions must match the token dimensions")
    frequencies = rope_theta ** (
        -jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim
    )
    if pairs is not None:
        if not 0 <= pairs <= head_dim // 2:
            raise ValueError("Invalid rotary pair count")
        frequencies = jnp.where(
            jnp.arange(head_dim // 2) < pairs, frequencies, 0
        )
    angles = position_array[..., None, None] * frequencies[None, None, None, :]
    angles = jnp.concatenate((angles, angles), axis=-1)
    dtype = jnp.float32 if accumulate_fp32 else x.dtype
    values = x.astype(dtype)
    first, second = jnp.split(values, 2, axis=-1)
    rotated = jnp.concatenate((-second, first), axis=-1)
    cosine = jnp.cos(angles).astype(x.dtype).astype(dtype)
    sine = jnp.sin(angles).astype(x.dtype).astype(dtype)
    return (values * cosine + rotated * sine).astype(x.dtype)
