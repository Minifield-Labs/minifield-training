"""Paired room simulation preserves the clean supervision timeline."""

from pathlib import Path
from unittest import mock

import numpy as np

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
