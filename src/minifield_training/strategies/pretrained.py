"""Verified pretrained admission through caller-supplied model adapters."""

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp

from minifield_training.artifacts import files
from minifield_training.checkpoints import tensors
from minifield_training.core import json_io
from minifield_training.kernels import types
from minifield_training.models import contracts


def stage_reference(
    model: Path,
    destination: Path,
    source: contracts.PretrainedSource,
    metadata_sha256: str,
) -> None:
    """Admit a pinned Python, JSON and Jinja snapshot before reference use."""
    destination.mkdir()
    digests = {}
    for path in model.iterdir():
        if path.suffix in (".py", ".json", ".jinja"):
            content = files.contained_file(model, path.name).read_bytes()
            digests[path.name] = hashlib.sha256(content).hexdigest()
            (destination / path.name).write_bytes(content)
    digest = json_io.digest(digests)
    if digest != metadata_sha256:
        raise ValueError("Unverified reference code or configuration")
    name = "model.safetensors"
    weights = files.verify(
        model, [files.FileEntry(name, source.weights_sha256)]
    )[name]
    (destination / name).symlink_to(weights.resolve())


def _verify_metadata(
    directory: Path, source: contracts.PretrainedSource
) -> Path:
    config_path = directory / "config.json"
    tokenizer_path = directory / "tokenizer.json"
    if json_io.digest_file(config_path) != source.config_sha256:
        raise ValueError("Pretrained config SHA-256 mismatch")
    if json_io.digest_file(tokenizer_path) != source.tokenizer_sha256:
        raise ValueError("Pretrained tokenizer SHA-256 mismatch")
    return config_path


def load_frozen(
    directory: Path,
    source: contracts.PretrainedSource,
    shapes: Mapping[str, tuple[int, ...]],
    *,
    prefixes: tuple[str, ...],
    dtype: types.DType = jnp.bfloat16,
    retain: bool = True,
) -> types.Parameters:
    """Check a pinned BF16 source and load the selected components.

    With retain=False, run the same checks and return an empty mapping.
    """
    _verify_metadata(directory, source)
    return tensors.load_frozen(
        directory / "model.safetensors",
        shapes,
        prefixes=prefixes,
        sha256=source.weights_sha256,
        dtype=dtype,
        retain=retain,
    )


def load_verified[ConfigT](
    directory: Path,
    source: contracts.PretrainedSource,
    model: contracts.PretrainedModel[ConfigT],
) -> tuple[ConfigT, dict[str, jax.Array]]:
    """Verify source files, then admit the model's exact backbone inventory.

    This warm start requires an explicit source and model adapter. It does not
    initialize task heads or restore a training-state checkpoint.
    """
    config_path = _verify_metadata(directory, source)
    config_value: object = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config_value, dict):
        raise ValueError("Pretrained config must be an object")
    cfg = model.parse_config(cast(dict[str, object], config_value))
    parameters = tensors.load_masters(
        directory / "model.safetensors",
        model.expected_shapes(cfg),
        source_dtype=model.source_dtype,
        sha256=source.weights_sha256,
    )
    model.validate_masters(parameters, cfg)
    return cfg, parameters
