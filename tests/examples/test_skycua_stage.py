"""Offline coverage of the cloud staging inventory and publication boundary."""

import hashlib
import io
from pathlib import Path
import time
from urllib import request

import pytest

from examples.skycua import stage
from minifield_training.artifacts import files


def test_staging_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Retry a truncated shard, restart offline and catch local corruption."""
    entries = {
        f"{phase}/{split}.jsonl"
        for phase in ("grounding", "action", "handoff", "collaboration")
        for split in ("train", "validation")
    }
    entries.update({"collaboration/compile.jsonl", "media/00.zip"})
    digest = hashlib.sha256(b"sample").hexdigest()
    sums = "".join(f"{digest}  {path}\n" for path in sorted(entries)).encode()
    monkeypatch.setattr(
        stage,
        "_SUMS",
        files.FileEntry("data/SHA256SUMS", hashlib.sha256(sums).hexdigest()),
    )
    monkeypatch.setattr(stage, "_WEIGHTS", {"model.safetensors": digest})
    monkeypatch.setattr(time, "sleep", lambda _: None)
    seen: list[str] = []
    shard = tmp_path / "data/media/00.zip"

    def response(url: str, *, timeout: int) -> io.BytesIO:
        assert timeout > 0
        seen.append(url)
        if "SHA256SUMS" in url:
            return io.BytesIO(sums)
        if "00.zip" in url:
            assert not shard.exists()
            if url.endswith("try=0"):
                return io.BytesIO(b"sam")
        return io.BytesIO(b"sample")

    monkeypatch.setattr(request, "urlopen", response)
    stage.download(tmp_path, workers=2, limit_shards=1)
    assert shard.read_bytes() == b"sample"
    assert (tmp_path / "model/model.safetensors").read_bytes() == b"sample"
    assert {
        p.relative_to(tmp_path / "data").as_posix()
        for p in (tmp_path / "data").rglob("*")
        if p.is_file()
    } == entries | {"SHA256SUMS"}
    seen.clear()
    stage.download(tmp_path, limit_shards=1)
    assert not seen
    shard.write_bytes(b"damage")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage.download(tmp_path, limit_shards=1)
    assert not seen


def test_stage_rejects_bad_digest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reject an invalid remote manifest before trusting any paths."""
    monkeypatch.setattr(
        request, "urlopen", lambda *a, **kw: io.BytesIO(b"untrusted")
    )
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="data/SHA256SUMS"):
        stage.download(tmp_path)
    assert not list((tmp_path / "data").iterdir())
