"""Paired room simulation preserves the clean supervision timeline."""

from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from examples.turn_detection import audio_cache
from examples.turn_detection import rough_audio


def test_room_replay(tmp_path: Path) -> None:
    """Check clean selection, causal echo, reproducibility and supervision."""
    raw = tmp_path / "raw/train"
    targets = tmp_path / "teacher-labels/train"
    raw.mkdir(parents=True)
    targets.mkdir(parents=True)
    names = ("a.npz", "a--1.npz")
    assert tuple(map(rough_audio.partner, names)) == names[::-1]
    impulse = np.zeros(5360, np.float32)
    impulse[0] = 1
    logits = np.arange(8, dtype=np.float32)[None]
    for name in names:
        np.savez(raw / name, pcm=impulse, playing=[True])
        np.savez(targets / name, logits=logits)

    def replay(name: str) -> rough_audio.Samples:
        mel = np.zeros((1, 32, 128), np.float32)
        with mock.patch.object(audio_cache, "mels", return_value=mel) as mels:
            rows = rough_audio.windows(tmp_path, name, [], seed=43)
        assert len(rows) == 1
        row = rows[0]
        assert row.input_ids == (1,)
        np.testing.assert_array_equal(row.logits, logits)
        np.testing.assert_array_equal(row.labels, [-1])
        return np.asarray(mels.call_args.args[0], dtype=np.float32)

    (wet,) = [n for n in names if not np.array_equal(replay(n), impulse)]
    np.savez(raw / wet, pcm=np.zeros_like(impulse), playing=[True])
    echo = replay(wet)
    np.testing.assert_array_equal(echo, replay(wet))
    assert 480 <= np.flatnonzero(echo)[0] <= 2400
    assert np.count_nonzero(echo) > 2
    assert np.abs(echo).max() <= 1


def test_background_plan() -> None:
    """Keep one side unmixed and use each unrelated conversation once."""
    pairs = ["a.npz", "b.npz", "c.npz"]
    names = pairs + [rough_audio.partner(n) for n in pairs]
    plan = rough_audio.background_plan(names, 43)
    assert plan == rough_audio.background_plan(names[::-1], 43)
    assert sorted(plan.values()) == pairs
    for name in pairs:
        (side,) = set(plan).intersection((name, rough_audio.partner(name)))
        assert plan[side] != name
    with pytest.raises(ValueError, match="two training"):
        rough_audio.background_plan(["a.npz", "a--1.npz"], 43)


def test_background_targets(tmp_path: Path) -> None:
    """Hear both distant voices while preserving an overlapping interruption."""
    raw = tmp_path / "raw/train"
    targets = tmp_path / "teacher-labels/train"
    raw.mkdir(parents=True)
    targets.mkdir(parents=True)
    playing = [True, False, True, True]
    mic = np.zeros(4 * 5120 + 240, np.float32)
    mic[10240:15360] = 0.4
    for name in ("a.npz", "a--1.npz"):
        np.savez(raw / name, pcm=mic, playing=playing)
    original = np.eye(8, dtype=np.float32)[[0, 0, 3, 0]]
    np.savez(targets / "a.npz", logits=original)
    first = np.zeros_like(mic)
    second = np.zeros_like(mic)
    first[:2560] = 0.1
    second[5120:7680] = -0.1
    second[10240:12800] = -0.1
    np.savez(raw / "b.npz", pcm=first, playing=[False] * 4)
    np.savez(raw / "b--1.npz", pcm=second, playing=[False] * 4)
    bank = np.eye(201, 128, dtype=np.float32)
    with mock.patch.object(audio_cache, "mels", wraps=audio_cache.mels) as mel:
        row = rough_audio.windows(tmp_path, "a.npz", bank, 43, donor="b.npz")[0]
    mixed = mel.call_args.args[0]
    assert 6 <= 20 * np.log10(0.4 / mixed[500]) <= 24
    assert mixed[6000] == -mixed[500]
    assert row.input_ids == (1, 0, 1, 1)
    np.testing.assert_array_equal(row.logits.argmax(1), [2, 2, 3, 0])
    np.testing.assert_array_equal(row.logits[2:], original[2:])
    np.testing.assert_array_equal(row.labels, [-1] * 4)
    again = rough_audio.windows(tmp_path, "a.npz", bank, 43, donor="b.npz")[0]
    np.testing.assert_array_equal(again.audio, row.audio)
    clean = rough_audio.windows(tmp_path, "a.npz", bank, 43)[0]
    np.testing.assert_array_equal(clean.logits, original)
    assert not np.array_equal(clean.audio, row.audio)
    with pytest.raises(ValueError, match="unrelated"):
        rough_audio.windows(tmp_path, "a.npz", bank, 43, donor="a--1.npz")
