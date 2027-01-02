"""Atomic Optax snapshots and verified, manifest-last Cloud Storage mirrors."""

import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import jax
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types

_FORMAT = "minifield.skycua-state/1"
_PARAMS = "params.safetensors"
_OPT = "optimizer.safetensors"
_MANIFEST = "manifest.json"


def _parts(
    state: Any,
) -> tuple[dict[str, types.Parameters], jax.tree_util.PyTreeDef]:
    if set(state) != {"params", "opt"} or not state["params"]:
        raise ValueError("Expected trainable parameters and Optax state")
    pairs, tree = jax.tree_util.tree_flatten_with_path(state["opt"])
    leaves = {jax.tree_util.keystr(k): x for k, x in pairs}
    if not leaves or len(leaves) != len(pairs):
        raise ValueError("Ambiguous optimizer inventory")
    return {_PARAMS: state["params"], _OPT: leaves}, tree


def _name(step: object) -> str:
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError("Expected a nonnegative update count")
    return f"step-{step:08d}"


def _inspect(directory: Path, *, adapter_only: bool = False) -> dict[str, Any]:
    manifest = files.read_json(directory, _MANIFEST)
    expected = {_PARAMS} if adapter_only else {_PARAMS, _OPT}
    inventory = {path.name for path in directory.iterdir()}
    if adapter_only:
        inventory.discard(_OPT)
    if (
        manifest.get("format") != _FORMAT
        or _name(manifest.get("step")) != directory.name
        or not json_io.object_map(manifest.get("identity"))
        or not manifest.get("optimizer_tree")
        or inventory != expected | {_MANIFEST}
    ):
        raise ValueError("Wrong checkpoint format, step or inventory")
    hashes = json_io.object_map(manifest.pop("files", None))
    if set(hashes) != {_PARAMS, _OPT}:
        raise ValueError("Wrong checkpoint manifest inventory")
    paths = files.verify(
        directory,
        (files.FileEntry(k, str(hashes[k])) for k in expected),
        expected_paths=frozenset(expected),
    )
    metadata = {"snapshot": json_io.digest(manifest)}
    for path in paths.values():
        with safe_open(path, framework="np", backend="pread") as source:
            if source.metadata() != metadata:
                raise ValueError("Checkpoint metadata mismatch")
    return manifest


def adapter(directory: Path) -> tuple[dict[str, Any], types.Parameters]:
    """Load the verified policy weights without the optimizer state."""
    manifest = _inspect(directory, adapter_only=True)
    with safe_open(
        directory / _PARAMS, framework="flax", backend="pread"
    ) as source:
        params = {key: source.get_tensor(key) for key in sorted(source.keys())}
    return manifest["identity"], params


def operation_head(directory: Path, identity: dict[str, object]) -> jax.Array:
    """Verify the snapshot but load only its operation matrix into memory."""
    manifest = _inspect(directory, adapter_only=True)
    if json_io.digest(manifest["identity"]) != json_io.digest(identity):
        raise ValueError(
            "Operation reference has a different training identity"
        )
    with safe_open(
        directory / _PARAMS, framework="flax", backend="pread"
    ) as source:
        head: jax.Array = source.get_tensor("action")
        return head


def save(
    root: Path,
    step: int,
    state: Any,
    identity: dict[str, object],
    destination: str | None = None,
) -> Path:
    """Commit one step locally, then verify its optional private mirror."""
    directory = root / _name(step)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    if not json_io.object_map(identity) or root.is_symlink():
        raise ValueError("Expected a run identity and ordinary output root")
    parts, tree = _parts(state)
    manifest: dict[str, object] = {
        "format": _FORMAT,
        "identity": identity,
        "step": step,
        "optimizer_tree": json_io.digest(str(tree)),
    }
    metadata = {"snapshot": json_io.digest(manifest)}
    root.mkdir(parents=True, exist_ok=True)
    with files.staged_directory(directory) as staged:
        hashes = {}
        for name, leaves in parts.items():
            arrays = {k: np.asarray(x, order="C") for k, x in leaves.items()}
            if not all(np.isfinite(x).all() for x in arrays.values()):
                raise ValueError(f"Nonfinite checkpoint tensors in {name}")
            save_file(arrays, staged / name, metadata=metadata)
            hashes[name] = json_io.digest_file(staged / name)
        files.write_json(staged / _MANIFEST, {**manifest, "files": hashes})
    if destination is not None:
        publish(directory, destination)
    return directory


def restore(
    directory: Path, template: Any, identity: dict[str, object]
) -> tuple[int, Any]:
    """Restore exact optimizer containers from an initialized template."""
    manifest = _inspect(directory)
    parts, tree = _parts(template)
    if json_io.digest(manifest["identity"]) != json_io.digest(
        identity
    ) or manifest["optimizer_tree"] != json_io.digest(str(tree)):
        raise ValueError("Checkpoint identity or optimizer tree mismatch")
    restored: dict[str, types.Parameters] = {}
    for name, leaves in parts.items():
        with safe_open(
            directory / name, framework="flax", backend="pread"
        ) as source:
            if set(source.keys()) != set(leaves):
                raise ValueError(f"Checkpoint inventory mismatch: {name}")
            result = {}
            for key, like in leaves.items():
                value: jax.Array = source.get_tensor(key)
                if (
                    value.shape != like.shape
                    or value.dtype != like.dtype
                    or not np.isfinite(np.asarray(value)).all()
                ):
                    raise ValueError(f"Invalid checkpoint tensor: {key}")
                result[key] = value
            restored[name] = result
    opt = jax.tree_util.tree_unflatten(tree, restored[_OPT].values())
    return manifest["step"], {"params": restored[_PARAMS], "opt": opt}


def _gcloud(*args: str) -> bytes:
    env = os.environ.copy()
    env["CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED"] = "False"
    command = ["gcloud", "storage", *args]
    for delay in (1, 2, 4):
        try:
            return subprocess.check_output(command, env=env, timeout=240)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            time.sleep(delay)
    return subprocess.check_output(command, env=env, timeout=240)


def _transport_hash(path: Path) -> str:
    """Match Cloud Storage's base64 MD5 field for non-composite uploads."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5")
    return base64.b64encode(digest.digest()).decode("ascii")


def _validate(destination: str) -> None:
    if (
        not destination.startswith("gs://")
        or not destination[5:].split("/")[0]
        or any(char in destination for char in "*?[]#")
    ):
        raise ValueError("Expected a Cloud Storage prefix")


def upload_report(path: Path, destination: str) -> None:
    """Store one immutable run record and verify the remote bytes."""
    _validate(destination)
    target = destination.rstrip("/") + "/" + path.name
    _gcloud("cp", "--no-clobber", str(path), target)
    if _gcloud("cat", target) != path.read_bytes():
        raise FileExistsError(f"Cloud checkpoint manifest mismatch: {target}")


def publish(directory: Path, destination: str) -> None:
    """Retry an immutable local step without overwriting an earlier snapshot."""
    _validate(destination)
    _inspect(directory)
    prefix = destination.rstrip("/") + f"/{directory.name}/"
    paths = [directory / _PARAMS, directory / _OPT]
    _gcloud("cp", "--no-clobber", *map(str, paths), prefix)
    items = json.loads(
        _gcloud(
            "objects",
            "list",
            "--raw",
            "--format=json",
            prefix + "*.safetensors",
        )
    )
    remote = {
        item["name"].split("/")[-1]: (int(item["size"]), item["md5Hash"])
        for item in items
    }
    local = {p.name: (p.stat().st_size, _transport_hash(p)) for p in paths}
    if remote != local:
        raise FileExistsError(f"Cloud checkpoint content mismatch: {prefix}")
    upload_report(directory / _MANIFEST, prefix)
