"""Synthetic paired recordings for causal resampling and holdout assignment."""

import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pytest

from examples.turn_detection import corpus


def test_holdout_keeps_indirect_connections_together() -> None:
    """A speaker appearing in more than one pair links all their recordings."""
    pairs = {f"r{i}": (f"a{i}", f"b{i}") for i in range(58)}
    pairs["r3"] = ("a1", "a2")
    split = corpus.partition(pairs)
    assert split == corpus.partition(dict(reversed(list(pairs.items()))))
    assert split["r1"] == split["r2"] == split["r3"]
    assert list(split.values()).count("train") == 46
    assert list(split.values()).count("validation") == 6
    assert list(split.values()).count("test") == 6


def _add(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    member = tarfile.TarInfo(name)
    member.size = len(data)
    archive.addfile(member, io.BytesIO(data))


def _metadata() -> bytes:
    return json.dumps(
        {
            "speakers": [
                {"channel": 1, "speaker_id": "speakerB"},
                {"channel": 0, "speaker_id": "speakerA"},
            ]
        }
    ).encode()


def _decode(payload: bytes) -> tuple[corpus.Samples, int]:
    """Stimulate different 320 ms intervals on the two channels."""
    pcm = np.zeros((3 * (2 * 5120 + 240) + 100, 2), np.float32)
    pcm[:, 1] = 0.0005
    pcm[100:14500, 1] = 0.15
    pcm[15600:30000, 0] = 0.125
    if payload == b"future":
        pcm[3 * (5120 + 240) :, 0] = 0.5
    return pcm, 48000


def test_cache_keeps_two_roles_in_the_same_split(tmp_path: Path) -> None:
    """Write both perspectives, checking causality and the 15 ms overlap."""
    shard = tmp_path / "shard.tar"
    with tarfile.open(shard, "w") as archive:
        for name in ("a", "b", "c"):
            _add(archive, name + ".json", _metadata())
            _add(archive, name + ".flac", b"future" if name == "b" else b"ok")
    raw = tmp_path / "raw"
    corpus.prepare([shard], raw, _decode, reverse=True, expected_sessions=3)
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split_counts"] == {"train": 1, "validation": 1, "test": 1}
    assert len(manifest["shared_speakers"]) == 2
    assert manifest["sessions"]["a"]["speakers"] == ["speakerA", "speakerB"]
    starts = []
    for name in ("a", "b"):
        directory = raw / manifest["sessions"][name]["split"]
        with np.load(directory / f"{name}.npz") as row:
            pcm = np.asarray(row["pcm"])
            assert pcm.dtype == np.float32
            assert pcm.shape == (10480,)
            starts.append(pcm[:5360])
            np.testing.assert_array_equal(row["playing"], [True, False])
        with np.load(directory / f"{name}--1.npz") as row:
            np.testing.assert_array_equal(row["playing"], [False, True])
            other = np.asarray(row["pcm"])
            np.testing.assert_allclose(other[200:300], 0.15, atol=1e-6)
    np.testing.assert_array_equal(starts[0], starts[1])


@pytest.mark.parametrize("member", ["../escape.json", "a.json"])
def test_unsafe_or_duplicate_metadata(tmp_path: Path, member: str) -> None:
    """Reject ambiguous members before writing any cache."""
    shard = tmp_path / "bad.tar"
    with tarfile.open(shard, "w") as archive:
        _add(archive, "a.json", _metadata())
        _add(archive, member, _metadata())
    with pytest.raises(ValueError, match="Invalid"):
        corpus.prepare([shard], tmp_path / "raw", _decode)
    assert not (tmp_path / "escape.json").exists()
