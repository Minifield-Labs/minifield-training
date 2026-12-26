"""Fail closed before loading any checkpoint-provided Python."""

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from examples.turn_detection import verify
from minifield_training.models.d1_omni import pretrained


def test_unverified_snapshot_fails_before_weight_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage exact pinned bytes without importing the model code."""
    source = tmp_path / "model"
    source.mkdir()
    metadata = {
        "model.py": b"raise AssertionError",
        "chat.jinja": b"{{ message }}",
        "config.json": b"{}",
    }
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in metadata.items()}
    encoded = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    monkeypatch.setattr(
        pretrained,
        "REFERENCE_METADATA_SHA256",
        hashlib.sha256(encoded).hexdigest(),
    )
    base = dataclasses.replace(
        pretrained.BASE, weights_sha256=hashlib.sha256(b"weights").hexdigest()
    )
    monkeypatch.setattr(pretrained, "BASE", base)
    for name, content in metadata.items():
        (source / name).write_bytes(content)
    extra = source / "extra.py"
    extra.write_bytes(b"raise AssertionError")
    with pytest.raises(ValueError, match="Unverified"):
        verify.stage_reference(source, tmp_path / "extra")
    extra.unlink()
    weights = source / "model.safetensors"
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify.stage_reference(source, tmp_path / "bad-weights")
    weights.write_bytes(b"weights")
    stage = tmp_path / "stage"
    verify.stage_reference(source, stage)
    assert (stage / weights.name).samefile(weights)
    assert {p.name: p.read_bytes() for p in stage.iterdir()} == {
        **metadata,
        weights.name: b"weights",
    }
    (source / "config.json").write_bytes(b'{"changed":true}')
    with pytest.raises(ValueError, match="Unverified"):
        verify.stage_reference(source, tmp_path / "bad-config")
