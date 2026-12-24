"""Symmetric groupwise weight encoding with a byte-exact STE forward."""

import math

import jax
import jax.numpy as jnp

GROUP_SIZE = 128
_LIMIT = {"int4": 7, "int8": 127, "fp8": 448}


def _fp8(x: jax.Array) -> jax.Array:
    """Round finite, saturated FP32 to E4M3FN with nearest-even ties."""
    # Explicit bit layout also works on accelerators without native FP8.
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
    sign = (bits >> 24) & 128
    exponent = jnp.maximum(((bits >> 23) & 255).astype(jnp.int32) - 127, -6)
    quantum = jax.lax.bitcast_convert_type((exponent + 124) << 23, jnp.float32)
    mantissa = jnp.rint(jnp.abs(x) / quantum).astype(jnp.int32)
    # The implicit leading bit advances the exponent, including subnormals.
    encoded = (exponent + 6) * 8 + mantissa
    return sign.astype(jnp.uint8) | encoded.astype(jnp.uint8)


def _float(code: jax.Array) -> jax.Array:
    magnitude = (code & 127).astype(jnp.int32)
    exponent = magnitude >> 3
    mantissa = (magnitude & 7) + jnp.where(exponent > 0, 8, 0)
    quantum = jax.lax.bitcast_convert_type(
        (jnp.maximum(exponent, 1) + 117) << 23, jnp.float32
    )
    value = jnp.where(code >= 128, -quantum, quantum) * mantissa
    return jnp.where(magnitude == 127, jnp.nan, value)


def encode(x: jax.Array, precision: str) -> tuple[jax.Array, jax.Array]:
    """Encode complete rows and store their exact FP32 group step sizes."""
    if precision not in _LIMIT or x.ndim < 2 or not x.size or x.shape[-1] % 2:
        raise ValueError("Expected an even-width matrix and fp8, int8 or int4")
    limit = _LIMIT[precision]
    width = math.gcd(x.shape[-1], GROUP_SIZE)
    rows = x.astype(jnp.float32).reshape(*x.shape[:-1], -1, width)
    scales = jnp.max(jnp.abs(rows), axis=-1) / limit
    step = jnp.where(scales == 0, 1.0, scales)
    normalized = jnp.clip(rows / step[..., None], -limit, limit).reshape(
        x.shape
    )
    if precision == "fp8":
        return _fp8(normalized), scales
    codes = jnp.rint(normalized).astype(jnp.int8).astype(jnp.uint8)
    if precision == "int4":
        codes = (codes[..., ::2] & 15) | (codes[..., 1::2] << 4)
    return codes, scales


def decode(codes: jax.Array, scales: jax.Array, precision: str) -> jax.Array:
    """Decode low-nibble-first INT4, signed INT8 or E4M3FN into BF16."""
    if (
        precision not in _LIMIT
        or codes.dtype != jnp.uint8
        or scales.dtype != jnp.float32
    ):
        raise ValueError("Invalid quantized representation")
    if precision == "fp8":
        levels = _float(codes)
    elif precision == "int8":
        levels = codes.astype(jnp.int8).astype(jnp.float32)
    else:
        nibbles = jnp.stack((codes & 15, codes >> 4), axis=-1)
        levels = ((nibbles.astype(jnp.int8) << 4) >> 4).astype(jnp.float32)
        levels = levels.reshape(*codes.shape[:-1], -1)
    width = math.gcd(levels.shape[-1], GROUP_SIZE)
    if scales.shape != (*levels.shape[:-1], levels.shape[-1] // width):
        raise ValueError("Scale shape does not match packed matrix")
    grouped = levels.reshape(*scales.shape, width)
    return (
        (grouped * scales[..., None]).reshape(levels.shape).astype(jnp.bfloat16)
    )


def effective(x: jax.Array, precision: str, *, ste: bool) -> jax.Array:
    """Use exact stored values, optionally passing gradients through."""
    result = decode(*encode(x, precision), precision)
    if not ste:
        return result
    residual = x - jax.lax.stop_gradient(x)
    return jax.lax.stop_gradient(result) + residual.astype(jnp.bfloat16)
