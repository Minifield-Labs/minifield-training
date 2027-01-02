"""Synthetic SkyCUA continuation and cloud publication contracts."""

import base64
import hashlib
import json
from pathlib import Path
import subprocess
import time
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import optax  # type: ignore[import-untyped]
import pytest
from safetensors import safe_open

from examples.skycua import persist

_IDENTITY: dict[str, object] = {"seed": 43, "phases": ("grounding", "action")}


def test_optax_continuation(tmp_path: Path) -> None:
    """Resume an AdamW update with exact moments and schedule."""
    params = {"box": jnp.arange(6.0).reshape(3, 2).T, "bias": jnp.array(0.5)}
    tx = optax.adamw(optax.constant_schedule(0.01))
    template = {"params": params, "opt": tx.init(params)}
    grads = jax.tree.map(jnp.ones_like, params)
    delta, opt = tx.update(grads, template["opt"], params)
    current = optax.apply_updates(params, delta)
    state = {"params": current, "opt": opt}
    path = persist.save(tmp_path, 1, state, _IDENTITY)
    assert path.name == "step-00000001"
    with safe_open(path / "params.safetensors", framework="np") as model:
        assert set(model.keys()) == {"box", "bias"}
        np.testing.assert_array_equal(model.get_tensor("box"), current["box"])
    step, resumed = persist.restore(path, template, _IDENTITY)
    assert step == 1
    expected = tx.update(grads, opt, current)
    actual = tx.update(grads, resumed["opt"], resumed["params"])
    assert str(jax.tree.structure(actual)) == str(jax.tree.structure(expected))
    for x, y in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(FileExistsError):
        persist.save(tmp_path, 1, state, _IDENTITY)
    with pytest.raises(ValueError, match="identity"):
        persist.restore(path, template, {"seed": 44})
    (path / "optimizer.safetensors").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        persist.restore(path, template, _IDENTITY)
    (path / "optimizer.safetensors").unlink()
    identity, adapter = persist.adapter(path)
    assert identity == {"seed": 43, "phases": ["grounding", "action"]}
    np.testing.assert_array_equal(adapter["box"], current["box"])
    with pytest.raises(ValueError, match="inventory"):
        persist.restore(path, template, _IDENTITY)
    (path / "params.safetensors").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        persist.adapter(path)


def test_operation_reference(tmp_path: Path) -> None:
    """An operation head must belong to the same training recipe."""
    head = jnp.arange(6.0).reshape(3, 2)
    state = {"params": {"action": head}, "opt": {"count": jnp.asarray(1)}}
    path = persist.save(tmp_path, 1, state, _IDENTITY)
    np.testing.assert_array_equal(persist.operation_head(path, _IDENTITY), head)
    with pytest.raises(ValueError, match="identity"):
        persist.operation_head(path, dict(_IDENTITY, seed=55))


def test_failure_is_atomic(tmp_path: Path) -> None:
    """A bad second file leaves no partial step behind."""
    state = {"params": {"x": jnp.zeros(1)}, "opt": [jnp.array(jnp.nan)]}
    with pytest.raises(ValueError, match="Nonfinite"):
        persist.save(tmp_path, 0, state, _IDENTITY)
    assert not list(tmp_path.iterdir())


def test_cloud_retries_and_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify payloads before the manifest and check retries."""
    destination = "gs://private/checkpoints"
    state = {"params": {"x": jnp.zeros(1)}, "opt": [jnp.array(0)]}
    path = persist.save(tmp_path, 0, state, _IDENTITY)
    manifest = (path / "manifest.json").read_bytes()
    records = [
        {
            "name": f"checkpoints/{path.name}/{p.name}",
            "size": str(p.stat().st_size),
            "md5Hash": base64.b64encode(
                hashlib.md5(p.read_bytes()).digest()
            ).decode(),
        }
        for p in path.glob("*.safetensors")
    ]
    listing = json.dumps(records).encode()
    timeout = subprocess.TimeoutExpired("gcloud", 240)
    process = mock.Mock(side_effect=[timeout, b"", listing, b"", manifest])
    monkeypatch.setattr(subprocess, "check_output", process)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    persist.publish(path, destination)
    commands = [c.args[0] for c in process.call_args_list]
    assert commands[0] == commands[1]
    assert commands[1][2:4] == ["cp", "--no-clobber"]
    assert commands[2][2:4] == ["objects", "list"]
    assert commands[3][2:4] == ["cp", "--no-clobber"]
    assert commands[4][2:] == [
        "cat",
        destination + "/step-00000000/manifest.json",
    ]
    process.side_effect = [b"", listing, b"", b"other run"]
    with pytest.raises(FileExistsError, match="manifest"):
        persist.publish(path, destination)
    records[0]["md5Hash"] = "changed"
    process.side_effect = [b"", json.dumps(records).encode()]
    with pytest.raises(FileExistsError, match="content"):
        persist.publish(path, destination)
