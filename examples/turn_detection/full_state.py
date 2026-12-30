"""Sharded full-model snapshots for the single-device turn experiment."""

import json
from pathlib import Path
import re
import tempfile

import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types
from minifield_training.optimizers import adafactor

_LIMIT = 512 * 1024**2
_FORMAT = "minifield.turn-full-state/1"


def latest(root: Path) -> int:
    """Return the newest published step, ignoring private staging paths."""
    return max(
        (
            int(p.name[5:])
            for p in root.glob("step-*")
            if re.fullmatch(r"step-[0-9]{8,}", p.name)
        ),
        default=0,
    )


def _groups(state: adafactor.State) -> dict[str, types.Parameters]:
    return {
        "params": state.params,
        "rows": state.rows,
        "columns": state.columns,
    }


def _shards(state: adafactor.State) -> dict[str, types.Parameters]:
    """Use a stable layout based only on expected tensor metadata."""
    shards: dict[str, types.Parameters] = {}
    current: types.Parameters = {}
    size = 0
    for group, leaves in _groups(state).items():
        for name, leaf in sorted(leaves.items()):
            nbytes = leaf.size * leaf.dtype.itemsize
            if not current or size + nbytes > _LIMIT:
                current = {}
                shards[f"state-{len(shards):05d}.safetensors"] = current
                size = 0
            current[f"{group}/{name}"] = leaf
            size += nbytes
    return shards


def save(root: Path, state: adafactor.State, step: int, identity: str) -> Path:
    """Write checked BF16 parameters and FP32 statistics, then publish."""
    directory = root / f"step-{step:08d}"
    if step < 1 or not identity or directory.exists():
        raise ValueError("Expected a new checkpoint with a positive cursor")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        staged = Path(scratch) / "checkpoint"
        staged.mkdir()
        digests = {}
        for name, leaves in _shards(state).items():
            path = staged / name
            arrays = {k: np.asarray(x, order="C") for k, x in leaves.items()}
            save_file(arrays, str(path))
            digests[name] = json_io.digest_file(path)
        files.write_json(
            staged / "manifest.json",
            {
                "format": _FORMAT,
                "step": step,
                "identity": identity,
                "shards": digests,
            },
        )
        staged.rename(directory)
    return directory


def restore(
    root: Path, template: adafactor.State, step: int, identity: str
) -> adafactor.State:
    """Resume only matching, complete snapshots with exact tensor metadata."""
    directory = root / f"step-{step:08d}"
    path = files.contained_file(directory, "manifest.json")
    manifest = json_io.object_map(json.loads(path.read_text(encoding="utf-8")))
    shards = _shards(template)
    hashes = json_io.object_map(manifest["shards"])
    if (
        manifest["format"] != _FORMAT
        or manifest["identity"] != identity
        or not isinstance(manifest["step"], int)
        or isinstance(manifest["step"], bool)
        or manifest["step"] != step
        or hashes.keys() != shards.keys()
    ):
        raise ValueError("Wrong full checkpoint identity, cursor or inventory")
    paths = files.verify(
        directory, [files.FileEntry(k, str(v)) for k, v in hashes.items()]
    )
    result = adafactor.State({}, {}, {})
    groups = _groups(result)
    for name, leaves in shards.items():
        with safe_open(
            paths[name], framework="flax", backend="pread"
        ) as source:
            if set(source.keys()) != set(leaves):
                raise ValueError("Unexpected checkpoint tensors")
            for key, like in leaves.items():
                group, leaf = key.split("/", 1)
                x = jnp.asarray(source.get_tensor(key))
                if x.shape != like.shape or x.dtype != like.dtype:
                    raise ValueError(f"Checkpoint tensor mismatch: {key}")
                host = np.asarray(x)
                if not np.isfinite(host).all() or (
                    group != "params" and np.any(host < 0)
                ):
                    raise ValueError(f"Invalid tensor values: {key}")
                groups[group][leaf] = x
    return result
