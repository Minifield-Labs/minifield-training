"""Test training-only expansion with tiny in-memory WebDataset members."""

import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

from examples.turn_detection import challenge_sample
from examples.turn_detection import combine
from examples.turn_detection import expansion
from examples.turn_detection import extra_corpora
from examples.turn_detection import train_data
from minifield_training.artifacts import files
from minifield_training.core import json_io

_PIN = "a" * 40


def _inputs(root: Path, fault: str = "") -> None:
    data = root / "datasets"
    original = data / "raw/manifest.json"
    probe = data / "independent/probe.json"
    holdout = data / "independent/raw/manifest.json"
    challenge = data / "challenge/raw/manifest.json"
    for path in (original, probe, holdout, challenge):
        path.parent.mkdir(parents=True, exist_ok=True)
    splits = ("train", "validation", "test")
    collision = "processed-" + challenge_sample.digest("good")[:24]
    files.write_json(
        original,
        {
            "split_counts": dict.fromkeys(splits, 1),
            "sessions": {
                split: {
                    "speakers": [split + "-a", split + "-b"],
                    "split": split,
                    "steps": 3,
                    "playing_steps": {
                        collision
                        if fault == "collision" and split == "test"
                        else split: 0
                    },
                }
                for split in splits
            },
        },
    )
    files.write_json(
        probe,
        {
            "processed": {
                "repo": extra_corpora.SOURCES["processed"],
                "revision": _PIN,
                "items": [f"data/{i}.tar" for i in range(3)]
                if fault == "multiple"
                else ["data/shard.tar"],
            }
        },
    )
    for path in (holdout, challenge):
        groups = extra_corpora.SOURCES if path == holdout else {"turn": ""}
        sessions = {}
        for source in groups:
            key = source if path == holdout else "challenge"
            digest = challenge_sample.digest(key)
            pair = [challenge_sample.digest(key + x) for x in ("-a", "-b")]
            if fault == key:
                pair[0] = "broken"
            name = source + "-" + digest[:24]
            sessions[name] = {
                "playing_steps": {name: 0, name + "--1": 0},
                "source": source,
                "split": "test",
                "session_hash": digest,
                "speakers": pair,
            }
        manifest = {
            "sessions": sessions,
            "split_counts": {"test": len(sessions)},
            "source_counts": dict.fromkeys(groups, 1),
            "evaluation_only": True,
            "revisions": {"processed": _PIN},
            "probe_sha256": json_io.digest_file(probe),
            "excluded_sha256": json_io.digest_file(original),
        }
        if path == challenge:
            manifest["challenge"] = {
                "identity": {"raw_sha256": json_io.digest_file(holdout)}
            }
        files.write_json(path, manifest)
    for path in (original, holdout, challenge):
        for row in json.loads(path.read_bytes())["sessions"].values():
            folder = path.parent / row["split"]
            folder.mkdir(exist_ok=True)
            for stem in row["playing_steps"]:
                duplicate = fault == (
                    row["split"] + "-pcm"
                    if path == original
                    else path.parent.parent.name + "-pcm"
                )
                pcm = np.full(
                    3 * 5120 + 240, 0.0 if duplicate else 0.5, np.float32
                )
                np.savez(folder / (stem + ".npz"), pcm=pcm)


def _download(filename: str, local_dir: str, **kwargs: str) -> Path:
    assert kwargs["revision"] == _PIN
    assert kwargs["repo_id"] == extra_corpora.SOURCES["processed"]
    path = Path(local_dir) / filename
    path.parent.mkdir()
    records = {
        "validation": ("g", "h"),
        "processed": ("g", "h"),
        "challenge": ("g", "h"),
        "reuse1": ("train-a", "h"),
        "reuse2": ("g", "processed-b"),
        "reuse3": ("challenge-a", "h"),
        "reuse4": ("g", "v2-a"),
        "good": ("free-a", "free-b"),
    }
    if path.stem.isnumeric():
        records = {
            f"good{path.stem}-{i}": (f"a{path.stem}-{i}", f"b{path.stem}-{i}")
            for i in range(6)
        }
    with tarfile.open(path, "w") as archive:
        for key, pair in records.items():
            payload = json.dumps(
                {
                    "speakers": [
                        {"channel": index, "speaker_id": speaker}
                        for index, speaker in enumerate(pair)
                    ]
                }
            ).encode()
            for suffix, data in ((".json", payload), (".flac", key.encode())):
                member = tarfile.TarInfo(key + suffix)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    return path


def _decode(
    library: object, stream: io.BytesIO, channels: int, seconds: int | None
) -> tuple[np.typing.NDArray[np.float32], int]:
    del library
    assert stream.read().startswith(b"good")
    assert channels == 2 and seconds is None
    wave = np.zeros((44100, 2), np.float32)
    wave[:, 1] = 0.125
    return wave, 44100


def test_write_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check training-only streams, hash-based exclusions and rerun checks."""
    _inputs(tmp_path)
    monkeypatch.setattr(extra_corpora, "_read_audio", _decode)
    api = SimpleNamespace(hf_hub_download=_download)
    raw = tmp_path / "datasets/expansion/raw"
    with pytest.raises(ValueError, match="Insufficient"):
        expansion.sample(api, None, tmp_path, count=2)
    assert not raw.exists()
    result = expansion.sample(api, None, tmp_path, count=1)
    assert result["training_only"] and not result["evaluation_only"]
    assert result["heldout_pcm_checked"] == 10
    assert result["seed"] == 61 and result["steps"] == 6
    assert result["split_counts"] == {"train": 1}
    assert result["excluded_sessions"] == 7
    assert result["excluded_speakers"] == 14
    assert result == expansion.sample(None, None, tmp_path, count=1)
    (row,) = result["sessions"].values()
    assert row["session_hash"] == challenge_sample.digest("good")
    assert row["split"] == "train" and row["prior_speaker_count"] == 0
    paths = sorted(raw.glob("*/*.npz"))
    assert len(paths) == 2
    for path in paths:
        assert path.parent.name == "train"
        with np.load(path, allow_pickle=False) as data:
            assert data["pcm"].shape == (3 * 5120 + 240,)
            assert np.array_equal(data["labels"], np.full(3, -1, np.int32))
            assert data["playing"].all() == (not path.stem.endswith("--1"))
    with pytest.raises(ValueError, match="inputs changed"):
        expansion.sample(None, None, tmp_path, count=1, seed=9)
    paths[0].write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        expansion.sample(None, None, tmp_path, count=1)


@pytest.mark.parametrize("bad", ("processed", "challenge", "missing"))
def test_reject_bad_exclusions(tmp_path: Path, bad: str) -> None:
    """Block malformed and absent exclusion records before any download."""
    _inputs(tmp_path, bad)
    if bad == "missing":
        (tmp_path / "datasets/raw/manifest.json").unlink()
    with pytest.raises(ValueError, match="identifier|Missing artifact"):
        expansion.sample(None, None, tmp_path)
    assert not (tmp_path / "datasets/expansion/raw").exists()


def test_shard_quota(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read only 2 shards for 5 eligible pairs and stop at the exact quota."""
    _inputs(tmp_path, "multiple")
    monkeypatch.setattr(extra_corpora, "_read_audio", _decode)
    calls: list[str] = []

    def download(filename: str, **kwargs: str) -> Path:
        calls.append(filename)
        return _download(filename, **kwargs)

    api = SimpleNamespace(hf_hub_download=download)
    rows = expansion.sample(api, None, tmp_path, count=5)["sessions"]
    ordered = sorted(
        [f"data/{i}.tar" for i in range(3)],
        key=lambda item: challenge_sample.digest(f"61:{item}"),
    )
    assert calls == ordered[:2]
    items = [row["item"] for row in rows.values()]
    assert items.count(ordered[0]) == 4 and items.count(ordered[1]) == 1


def _caches(root: Path, fault: str = "") -> None:
    _inputs(root, fault)
    expansion.sample(
        SimpleNamespace(hf_hub_download=_download), None, root, count=1
    )
    data = root / "datasets"
    for base in (data, data / "expansion"):
        labels = (root if base == data else base) / "teacher-labels"
        folders = (labels, base / "features", base / "full")
        index = json.loads((base / "raw/manifest.json").read_bytes())
        for row in index["sessions"].values():
            for stem in row["playing_steps"]:
                key = row["split"] + "/" + stem + ".npz"
                teacher, frozen, full = (folder / key for folder in folders)
                for path in (teacher, frozen, full):
                    path.parent.mkdir(parents=True, exist_ok=True)
                logits = np.zeros((3, 8), np.float32)
                np.savez(teacher, logits=logits)
                raw = json_io.digest_file(base / "raw" / key)
                if fault == "raw" and base == data:
                    raw = "d" * 64
                source = json_io.canonical(["turn-v1", key, raw, "pin", 3])
                identity = json_io.canonical(
                    [source, "recipe", json_io.digest_file(teacher)]
                )
                playing = np.zeros(3, np.bool_)
                targets = np.full(3, -1, np.int32)
                np.savez(
                    frozen,
                    identity=identity,
                    audio=np.zeros((3, 4, 768), np.float32),
                    logits=logits,
                    playing=playing,
                    labels=targets,
                )
                digest = json_io.digest_file(frozen)
                if base != data and fault == "stale":
                    digest = "f" * 64
                identity = json_io.canonical(
                    ["turn-inputs-v1", "full", key, digest, "recipe"]
                )
                np.savez(
                    full,
                    identity=identity,
                    mode="full",
                    audio=np.zeros((3, 32, 128), np.float32),
                    logits=logits,
                    playing=playing,
                    labels=targets,
                )
        for folder in folders:
            files.write_json(
                folder / "manifest.json",
                {
                    path.relative_to(folder).as_posix(): json_io.digest_file(
                        path
                    )
                    for path in folder.glob("*/*.npz")
                },
            )


def test_combined_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read both modes, preserve each original file and verify scratch reuse."""
    root = tmp_path / "experiment"
    output = tmp_path / "scratch"
    fresh = tmp_path / "fresh"
    monkeypatch.setattr(extra_corpora, "_read_audio", _decode)
    _caches(root)
    with pytest.raises(ValueError, match="separate"):
        combine.build(root, root / "datasets")
    with pytest.raises(ValueError, match="Invalid artifact directory"):
        combine.verify(root, output)
    assert not output.exists()
    combine.build(root, output)
    combine.verify(root, output)
    combine.build(root, output)
    combine.build(root, fresh)
    assert (output / "inputs.json").read_bytes() == (
        fresh / "inputs.json"
    ).read_bytes()
    for folder, mode in (("features", "lora"), ("full", "full")):
        merged = train_data.verified_manifest(output / folder)
        original = train_data.verified_manifest(root / "datasets" / folder)
        assert original.items() <= merged.items()
        assert merged == train_data.verified_manifest(fresh / folder)
        rows, _ = train_data.read(output / folder, 32, 8, mode=mode)
        assert {k: len(v) for k, v in rows.items()} == {
            "train": 3,
            "validation": 1,
            "test": 1,
        }
    (output / "features/test/test.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        combine.build(root, output)
    train_data.verified_manifest(root / "datasets/features")


@pytest.mark.parametrize(
    ("fault", "error"),
    (("collision", "collision"), ("stale", "identity"), ("raw", "identity")),
)
def test_reject_mixed_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, error: str
) -> None:
    """Fail before publication on cross-split collisions or stale mel inputs."""
    root = tmp_path / "experiment"
    output = tmp_path / "scratch"
    monkeypatch.setattr(extra_corpora, "_read_audio", _decode)
    _caches(root, fault)
    with pytest.raises(ValueError, match=error):
        combine.build(root, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "source", ("validation", "test", "independent", "challenge")
)
def test_block_pcm_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """Identical audio under unrelated recording IDs blocks publication."""
    _inputs(tmp_path, source + "-pcm")
    monkeypatch.setattr(extra_corpora, "_read_audio", _decode)
    with pytest.raises(ValueError, match="duplicates held-out PCM"):
        expansion.sample(
            SimpleNamespace(hf_hub_download=_download), None, tmp_path, count=1
        )
    assert not (tmp_path / "datasets/expansion/raw").exists()
