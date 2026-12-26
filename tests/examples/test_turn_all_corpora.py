"""Exercise resumable private ingestion with synthetic paired recordings."""

import io
import json
from pathlib import Path
import tarfile
from typing import Any
from unittest import mock

import numpy as np
import pytest

from examples.turn_detection import all_corpora
from examples.turn_detection import challenge_sample
from examples.turn_detection import corpus
from examples.turn_detection import extra_corpora
from examples.turn_detection import prepare
from examples.turn_detection import recording_pool
from minifield_training.artifacts import files


def test_staging_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the signed request and chained exception out of CLI errors."""
    root = "/content/drive/MyDrive/Minifield/LFM-Turn-Detection"
    monkeypatch.setattr("sys.argv", ["all_corpora", "--root", root])
    monkeypatch.setattr(extra_corpora, "colab_client", mock.Mock())
    monkeypatch.setattr(all_corpora, "importlib", mock.Mock())
    monkeypatch.setattr(
        all_corpora, "build", mock.Mock(side_effect=ConnectionError("private"))
    )
    with pytest.raises(RuntimeError, match="ConnectionError") as error:
        all_corpora.main()
    assert "private" not in str(error.value)
    assert error.value.__suppress_context__


def test_transitive_aliases() -> None:
    """Exclude swapped pairs and channel aliases even across multiple hops."""

    def row(key: str, pair: str, channels: str) -> dict[str, Any]:
        return {
            "ids": [key],
            "speakers": list(pair),
            "pcm": list(channels),
            "envelope": [],
        }

    rows = {
        "one": row("q", "ab", "12"),
        "two": row("r", "ab", "34"),
        "three": row("q", "cd", "56"),
        "duplicate": row("s", "xy", "65"),
        "near": row("t", "xy", "78"),
        "swapped": row("u", "ba", "90"),
        "held": row("v", "fe", "15"),
        "held-pair": row("m", "ef", "JK"),
    }
    rows["near"]["envelope"] = [-21, -45, -38] * 40
    rows["held"]["envelope"] = [-15, -39, -32] * 40
    kept, result = recording_pool.resolve(rows, {"held": ["f", "e"]})
    assert kept == ["two", "swapped"]
    assert result["training_pairs"] == 1
    assert result["shared_speakers"] == 0
    with pytest.raises(ValueError, match="Missing"):
        recording_pool.resolve(rows, {"absent": ["x", "y"]})


def _plan(api: Any, data: Path, sources: str) -> dict[str, Any]:
    del api, data
    assert sources == "all"
    names = ("original", "processed", "v2", "turn")
    return {
        "format": "minifield.all-corpora/1",
        "exclusions": {"raw/manifest.json": "b" * 64},
        "attribution": "synthetic",
        "private_research": True,
        "items": {k: [k] for k in names},
        "repositories": {k: k for k in names},
        "revisions": dict.fromkeys(names, "a" * 40),
    }


class _Hub:
    """Serve synthetic paired archive members and turn metadata."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def hf_hub_download(
        self, filename: str, local_dir: str, **kwargs: str
    ) -> Path:
        assert kwargs["revision"] == "a" * 40
        self.calls.append(filename)
        path = Path(local_dir) / filename
        if filename == "turn/metadata.json":
            path.parent.mkdir()
            files.write_json(
                path,
                {
                    "task_id": "turn",
                    "speaker_1_actor_id": "a",
                    "speaker_2_actor_id": "b",
                },
            )
            return path
        names = (
            ["original", "val", "test"]
            if filename == "original"
            else [filename, "alias"]
            if filename == "processed"
            else [filename]
        )
        with tarfile.open(path, "w") as out:
            for key in names:
                speakers = (key + "-a", key + "-b")
                meta = json.dumps(
                    {
                        "session_id": {
                            "original": "OriginalID",
                            "alias": "VAL",
                        }.get(key, key),
                        "speakers": [
                            {"channel": i, "speaker_id": person}
                            for i, person in enumerate(speakers)
                        ],
                    }
                ).encode()
                for suffix, payload in (
                    (".json", meta),
                    (".flac", key.encode()),
                ):
                    info = tarfile.TarInfo(key + suffix)
                    info.size = len(payload)
                    out.addfile(info, io.BytesIO(payload))
        return path


def _recording(
    library: Any, hub: extra_corpora.Hub, key: str, payload: bytes | None = None
) -> tuple[corpus.Samples, int]:
    del library, hub
    assert payload is None or payload.decode() == key
    wave = np.random.default_rng(sum(key.encode())).normal(0, 0.01, (48000, 2))
    return wave.astype(np.float32), 48000


def test_staging_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publish only after all sources are scanned and admit both roles."""
    data = tmp_path / "datasets"
    for name in ("raw", "independent/raw", "challenge/raw"):
        directory = data / name
        directory.mkdir(parents=True)
        rows = (
            {
                k: {"split": k, "speakers": [k + "-a", k + "-b"]}
                for k in ("val", "test")
            }
            if name == "raw"
            else {}
        )
        files.write_json(directory / "manifest.json", {"sessions": rows})
    monkeypatch.setattr(all_corpora, "plan", _plan)
    monkeypatch.setattr(extra_corpora, "stereo_recording", _recording)
    api = _Hub()
    raw = data / "all/raw"
    assert all_corpora.build(api, None, tmp_path, "all", 2) is None
    assert api.calls == ["original", "processed"]
    assert not (raw / "manifest.json").exists()
    index = all_corpora.build(api, None, tmp_path, "all")
    assert index and index["source_counts"] == dict.fromkeys(
        ("original", "processed", "v2", "turn"), 1
    )
    assert index["steps"] == 24
    assert index["exclusions"] == _plan(None, data, "all")["exclusions"]
    alias = "processed-" + challenge_sample.digest("alias")[:24]
    assert index["excluded_recordings"][alias] == "held_pair_or_alias"
    original = "original-" + challenge_sample.digest("original")[:24]
    assert set(index["sessions"][original]["ids"]) == {
        challenge_sample.digest(s)
        for s in ("original", "OriginalID", "originalid")
    }
    assert index == all_corpora.build(api, None, tmp_path, "all")
    assert api.calls == ["original", "processed", "v2", "turn/metadata.json"]
    keys = prepare.session_keys(raw, None, False, train_only=True)
    assert len(keys) == 8
    name = "train/original-" + challenge_sample.digest("original")[:24]
    with (
        np.load(raw / (name + ".npz")) as left,
        np.load(raw / (name + "--1.npz")) as right,
    ):
        assert left["pcm"].shape == right["pcm"].shape == (15600,)
        assert not np.array_equal(left["pcm"], right["pcm"])
        np.testing.assert_array_equal(
            left["playing"], corpus.playback(right["pcm"])
        )
    monkeypatch.setattr(
        all_corpora, "_identity", lambda *_: _plan(None, data, "all")
    )
    all_corpora.verify(raw, index, root=tmp_path, verify_bytes=False)
    for mutation in (
        {"ids": [challenge_sample.digest("val")]},
        {"session_hash": challenge_sample.digest("test")},
        {"speakers": [challenge_sample.digest(s) for s in ("val-b", "val-a")]},
    ):
        sessions = dict(index["sessions"])
        sessions[original] = {**sessions[original], **mutation}
        with pytest.raises(ValueError, match="held-out"):
            all_corpora.verify(
                raw,
                dict(index, sessions=sessions),
                root=tmp_path,
                verify_bytes=False,
            )
    with pytest.raises(ValueError, match="plan"):
        all_corpora.verify(
            raw, dict(index, revisions={}), root=tmp_path, verify_bytes=False
        )
    with pytest.raises(ValueError, match="pool"):
        all_corpora.verify(raw, dict(index, steps=0), verify_bytes=False)
    (raw / keys[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        all_corpora.build(api, None, tmp_path, "all")
