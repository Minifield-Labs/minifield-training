"""Playback and microphone cache alignment through the dense batch engine."""

from pathlib import Path

import numpy as np
import pytest

from examples.turn_detection import train_data
from minifield_training.core import json_io


def _manifest(directory: Path) -> str:
    hashes = {
        str(path.relative_to(directory)): json_io.digest_file(path)
        for path in directory.glob("*/*.npz")
    }
    (directory / "manifest.json").write_text(
        json_io.canonical(hashes), encoding="utf-8"
    )
    return json_io.digest(hashes)


def test_projected_cache(tmp_path: Path) -> None:
    """Keep the full digest and check unused bytes before decoding windows."""
    for split in train_data.SPLITS:
        directory = tmp_path / split
        directory.mkdir()
        np.savez(
            directory / f"{split}.npz",
            mode="upper" if split == "train" else "lora",
            audio=np.zeros((2, 4, 8), np.float16),
            playing=np.ones(2, np.bool_),
            logits=np.eye(8, dtype=np.float32)[:2],
        )
    digest = _manifest(tmp_path)
    with pytest.raises(ValueError, match="Expected lora cache"):
        train_data.read(tmp_path, 1, 0)
    data, actual = train_data.read(
        tmp_path, 1, 0, splits=("validation", "test")
    )
    assert actual == digest
    assert list(data) == ["validation", "test"]
    assert [row.id for row in data["test"]] == ["test:0", "test:1"]
    for splits in ((), ("test", "test"), ("other",)):
        with pytest.raises(ValueError, match="split selection"):
            train_data.read(tmp_path, 1, 0, splits=splits)
    train = tmp_path / "train/train.npz"
    train.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        train_data.read(tmp_path, 1, 0, splits=("test",))
    train.rename(tmp_path / "train/validation.npz")
    _manifest(tmp_path)
    with pytest.raises(ValueError, match="repeated"):
        train_data.read(tmp_path, 1, 0, splits=("test",))


def test_independent_cache(tmp_path: Path) -> None:
    """Projecting test sessions still requires the complete training cache."""
    (tmp_path / "test").mkdir()
    np.savez(
        tmp_path / "test/a.npz",
        audio=np.zeros((1, 4, 8), np.float16),
        playing=np.ones(1, np.bool_),
        logits=np.eye(8, dtype=np.float32)[:1],
    )
    digest = _manifest(tmp_path)
    with pytest.raises(ValueError, match="required split"):
        train_data.read(tmp_path, 1, 0, splits=("test",))
    with pytest.raises(ValueError, match="split selection"):
        train_data.read(tmp_path, 1, 0, evaluation_only=True, splits=("test",))
    data, actual = train_data.read(tmp_path, 1, 0, evaluation_only=True)
    assert actual == digest and data["test"][0].id == "a:0"


def test_sessions_score_once_and_replay_on_boundaries(tmp_path: Path) -> None:
    """Keep two context steps, one final tail and isolated splits."""
    for split in train_data.SPLITS:
        directory = tmp_path / split
        directory.mkdir()
        np.savez(
            directory / f"{split}.npz",
            audio=np.zeros((7, 4, 8), np.float16),
            playing=np.arange(7) % 2 == 0,
            logits=np.eye(8, dtype=np.float32)[:7],
        )
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="inventory"):
        train_data.read(tmp_path, 3, 2)
    _manifest(tmp_path)
    data, _ = train_data.read(tmp_path, 3, 2)
    records = data["train"]
    strategy = train_data.batches(2, 5, 8)
    first, last = strategy.iter_updates(records, seed=1, shuffle=False)
    resumed = next(
        strategy.iter_updates(records, seed=1, start_update=1, shuffle=False)
    )
    assert first.example_ids == ("train:0", "train:3")
    np.testing.assert_array_equal(
        first.microbatches["input_ids"][0, 1], [0, 1, 0, 1, 0]
    )
    np.testing.assert_array_equal(
        first.microbatches["score"][0], [[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]]
    )
    np.testing.assert_array_equal(
        last.microbatches["score"][0], [[0, 0, 1, 0, 0], [0, 0, 0, 0, 0]]
    )
    np.testing.assert_array_equal(last.microbatches["labels"], -1)
    for name, value in last.microbatches.items():
        np.testing.assert_array_equal(resumed.microbatches[name], value)
    scores = []
    for batch in (first, last):
        real = batch.microbatches["score"]
        scores.extend(np.asarray(batch.microbatches["logits"])[real].argmax(-1))
    assert scores == list(range(7))
    (tmp_path / "test" / "test.npz").rename(tmp_path / "test" / "train.npz")
    _manifest(tmp_path)
    with pytest.raises(ValueError, match="repeated"):
        train_data.read(tmp_path, 3, 2)


def test_silent_length_mismatch_is_rejected() -> None:
    """One extra teacher row can shift a complete recording."""
    with pytest.raises(ValueError, match="Invalid session"):
        train_data.windows(
            "shift",
            np.zeros((2, 4, 8), np.float16),
            np.ones(2, np.bool_),
            np.zeros((3, 8), np.float32),
            np.full(2, -1, np.int32),
            steps=3,
            context=1,
        )


@pytest.mark.parametrize(
    "mode,history,frames,width", [("upper", 16, 4, 8), ("full", 60, 32, 128)]
)
def test_audio_replay_alignment(
    tmp_path: Path, mode: str, history: int, frames: int, width: int
) -> None:
    """Signed offsets align left padding, real history and fresh targets."""
    n = 69
    times = np.arange(1, n + 1, dtype=np.float32)
    for split in train_data.SPLITS:
        directory = tmp_path / split
        directory.mkdir()
        np.savez(
            directory / f"{split}.npz",
            mode=np.asarray(mode),
            audio=np.broadcast_to(times[:, None, None], (n, frames, width)),
            playing=times % 2 == 1,
            logits=np.broadcast_to(times[:, None], (n, 8)),
        )
    _manifest(tmp_path)
    with pytest.raises(ValueError, match="Expected lora cache"):
        train_data.read(tmp_path, 32, 2)
    rows, _ = train_data.read(tmp_path, 32, 2, mode=mode)
    strategy = train_data.batches(3, 34, 8, mode=mode)
    batch = next(
        strategy.iter_updates(rows["train"], seed=0, shuffle=False)
    ).microbatches
    np.testing.assert_array_equal(
        batch["audio_start"], [[-history, 30 - history, 62 - history]]
    )
    sequence = np.asarray(batch["audio"])[0, :, :, 0, 0]
    np.testing.assert_array_equal(sequence[0, :history], 0)
    np.testing.assert_array_equal(
        sequence[2, :history], times[62 - history : 62]
    )
    score = np.asarray(batch["score"])[0]
    np.testing.assert_array_equal(sequence[:, history:][score], times)
    np.testing.assert_array_equal(
        np.asarray(batch["logits"])[0, :, :, 0][score], times
    )


def test_training_manifest_only(tmp_path: Path) -> None:
    """Train-only inputs need a complete inventory and an explicit reader."""
    train = tmp_path / "train"
    train.mkdir()
    np.savez(train / "new.npz", payload=np.arange(3))
    _manifest(tmp_path)
    assert set(train_data.verified_manifest(tmp_path, train_only=True)) == {
        "train/new.npz"
    }
    with pytest.raises(ValueError, match="required split"):
        train_data.read(tmp_path, 3, 0)
    with pytest.raises(ValueError, match="required split"):
        train_data.verified_manifest(tmp_path, evaluation_only=True)
    with pytest.raises(ValueError, match="Conflicting"):
        train_data.verified_manifest(
            tmp_path, train_only=True, evaluation_only=True
        )
    np.savez(train / "undeclared.npz", payload=np.arange(2))
    with pytest.raises(ValueError, match="inventory"):
        train_data.verified_manifest(tmp_path, train_only=True)
    (tmp_path / "test").mkdir()
    np.savez(tmp_path / "test/leak.npz", payload=np.arange(2))
    _manifest(tmp_path)
    with pytest.raises(ValueError, match="only in train"):
        train_data.verified_manifest(tmp_path, train_only=True)
