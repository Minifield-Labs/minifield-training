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
    assert manifest["shared_microphones"] == manifest["shared_speakers"]
    assert len(manifest["shared_pairs"]) == 1
    relinked = tmp_path / "relinked"
    corpus.repartition(raw, relinked)
    reverse = list(relinked.glob("*/*--1.npz"))
    assert sorted(p.stem for p in reverse) == ["a--1", "b--1", "c--1"]
    for path in reverse:
        assert path.with_name(path.name.replace("--1", "")).is_file()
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


def test_connected_graph_keeps_each_microphone_private() -> None:
    """Shared playback mustn't force a microphone into two partitions."""
    counts = [1] * 6 + [2] * 3 + [3] + [4] * 5 + [5] + [6] * 3
    pairs = {
        f"s{i}-{n}": (f"mic{i}", "playback")
        for i, count in enumerate(counts)
        for n in range(count)
    }
    split = corpus.partition(pairs)
    assert split == corpus.partition(dict(reversed(list(pairs.items()))))
    for name, count in (("train", 46), ("validation", 6), ("test", 6)):
        subset = [key for key, value in split.items() if value == name]
        assert len(subset) == count
        mic = {pairs[key][0] for key in subset}
        assert len(mic) >= 3
        assert all(split[key] == name for key in pairs if pairs[key][0] in mic)
    with pytest.raises(ValueError, match="microphone speakers"):
        corpus.partition({str(i): ("single", "common") for i in range(5)})


def test_holdout_count_precedes_shared_speaker_cost() -> None:
    """Keep both 10% targets even when a speaker spans all 3 splits."""
    pairs = {
        "a": ("a", "left"),
        "b": ("b", "left"),
        "c1": ("c", "left"),
        "c2": ("c", "right"),
    }
    pairs.update({f"d{i}": ("d", "right") for i in range(6)})
    split = corpus.partition(pairs)
    assert {split["a"], split["b"]} == {"validation", "test"}
    assert split["c1"] == split["c2"] == split["d0"] == "train"


def test_repartition_minimizes_cross_role_overlap(tmp_path: Path) -> None:
    """Three linked triples can share just the playback-only speaker."""
    raw = tmp_path / "raw"
    (raw / "train").mkdir(parents=True)
    sessions = {}
    for group in range(3):
        for i in range(3):
            mic = f"g{group}m{i}"
            for other in ("shared", f"g{group}m{(i + 1) % 3}"):
                key = f"{mic}-{other}"
                sessions[key] = {
                    "speakers": [mic, other],
                    "split": "train",
                    "steps": 1,
                    "playing_steps": {key: 0},
                }
                np.savez(
                    raw / "train" / f"{key}.npz",
                    pcm=np.zeros(5360, np.float32),
                    playing=np.array([False]),
                )
    original = json.dumps({"sessions": sessions, "reverse": False})
    (raw / "manifest.json").write_text(original, encoding="utf-8")
    revised = tmp_path / "revised"
    report = corpus.repartition(raw, revised)
    assert report["shared_microphones"] == {}
    assert report["shared_speakers"] == {
        "shared": ["test", "train", "validation"]
    }
    assert report["shared_pairs"] == []
    assert report["microphone_counts"] == {
        "train": 3,
        "validation": 3,
        "test": 3,
    }
    assert (raw / "manifest.json").read_text(encoding="utf-8") == original
    for path in revised.glob("*/*.npz"):
        assert path.samefile(raw / "train" / path.name)
    assert len(list(revised.glob("*/*.npz"))) == len(sessions)
    with pytest.raises(ValueError, match="destination"):
        corpus.repartition(raw, revised)
    with pytest.raises(ValueError, match="destination"):
        corpus.repartition(raw, raw / "nested")


def test_processed_sample_rate() -> None:
    """Both supported input rates preserve the causal 1 ms group delay."""
    for rate in (44100, 48000):
        stereo = np.zeros((rate, 2), np.float32)
        stereo[0, 0] = 1
        stereo[:, 1] = 0.2
        pcm = corpus.resample(stereo, rate)
        assert pcm.shape == (3 * 5120 + 240, 2)
        assert pcm[:, 0].argmax() == 16
        np.testing.assert_allclose(pcm[64:, 1], 0.2, atol=1e-5)
