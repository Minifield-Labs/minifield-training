"""Strict safetensors admission for FP32 masters and frozen BF16 weights."""

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import deserialize
from safetensors import safe_open

from minifield_training.core import json_io
from minifield_training.kernels import types

_DTYPES = {"BF16", "F16", "F32"}


def load_frozen(
    path: Path,
    shapes: Mapping[str, tuple[int, ...]],
    *,
    sha256: str,
    prefixes: tuple[str, ...],
    dtype: types.DType = jnp.bfloat16,
    retain: bool = True,
) -> types.Parameters:
    """Check complete BF16 subtrees and return their requested values.

    With retain=False, verify each selected tensor and return an empty mapping.
    """
    if not shapes or not prefixes or not all(prefixes):
        raise ValueError("Expected a nonempty frozen inventory and prefixes")
    if dtype not in (jnp.float32, jnp.bfloat16):
        raise ValueError("Frozen weights require float32 or bfloat16")
    if json_io.digest_file(path) != sha256:
        raise ValueError("Pretrained tensor SHA-256 mismatch")
    result: types.Parameters = {}
    # The Rust extension has no type annotations on the context manager.
    with safe_open(path, framework="flax", backend="pread") as source:
        names = source.keys()
        keys = {name for name in names if name.startswith(prefixes)}
        if keys != set(shapes):
            raise ValueError("Frozen tensor inventory mismatch")
        for name, shape in shapes.items():
            value: jax.Array = source.get_tensor(name)
            if value.shape != shape or value.dtype != jnp.bfloat16:
                raise ValueError(f"Expected BF16 tensor {name} with {shape}")
            if not np.isfinite(np.asarray(value)).all():
                raise ValueError(f"Non-finite pretrained tensor: {name}")
            if retain:
                result[name] = value.astype(dtype)
            del value
    return result


def load_masters(
    path: Path,
    expected_shapes: Mapping[str, tuple[int, ...]],
    *,
    source_dtype: str,
    sha256: str,
) -> dict[str, jax.Array]:
    """Verify an immutable source and cast its exact tensor set to FP32.

    The maintained safetensors parser validates the file format. Its NumPy
    adapter can't represent BF16, so only that value conversion is local.
    """
    if json_io.digest_file(path) != sha256:
        raise ValueError("Pretrained tensor SHA-256 mismatch")
    if source_dtype not in _DTYPES:
        raise ValueError("Unsupported pretrained source dtype")
    decoded = deserialize(path.read_bytes())  # type: ignore[no-untyped-call]
    values = {name: item for name, item in decoded}
    if set(values) != set(expected_shapes):
        raise ValueError(
            "Pretrained tensor inventory mismatch; "
            f"missing={sorted(set(expected_shapes) - set(values))}, "
            f"extra={sorted(set(values) - set(expected_shapes))}"
        )
    result: dict[str, jax.Array] = {}
    for name, shape in expected_shapes.items():
        item = values[name]
        if tuple(item["shape"]) != shape or item["dtype"] != source_dtype:
            raise ValueError(f"Pretrained tensor shape/dtype mismatch: {name}")
        raw = cast(bytes, item["data"])
        if source_dtype == "BF16":
            bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            value = bits.view(np.float32).reshape(shape)
        else:
            native = "<f2" if source_dtype == "F16" else "<f4"
            value = np.frombuffer(raw, dtype=native).astype(np.float32)
            value = value.reshape(shape)
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite pretrained tensor: {name}")
        result[name] = jnp.asarray(value, dtype=jnp.float32)
    return result
