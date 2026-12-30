"""Check training membership and event timing through the actual window path."""

import json
from pathlib import Path

import numpy as np
import pytest

from examples.turn_detection import onset_training
from examples.turn_detection import rough_audio
from examples.turn_detection import training_cues
from minifield_training.core import json_io


def test_sparse_exposures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cue at the last step stays visible in context without extra repeats."""
    raw = tmp_path / "raw"
    targets = tmp_path / "teacher-labels/train"
    targets.mkdir(parents=True)
    (raw / "train").mkdir(parents=True)
    pair = ("turn-a", "turn-a--1")
    reference = np.eye(8, dtype=np.float32)[[1] * 34]
    for key in pair:
        np.savez(
            raw / "train" / key,
            pcm=np.zeros(34 * 5120 + 240, np.float32),
            playing=np.arange(34) >= 31,
        )
        np.savez(targets / key, logits=reference)
    session = {
        "split": "train",
        "source": "turn",
        "steps": 34,
        "playing_steps": dict.fromkeys(pair, 3),
    }
    manifest = raw / "manifest.json"
    manifest.write_text(json.dumps({"sessions": {"turn-a": session}}))
    monkeypatch.setattr(
        training_cues, "RAW_SHA256", json_io.digest_file(manifest)
    )
    onset = "Floor-taking Cooperative Interruption"
    ack = "Continuer Backchannel"
    tracks = [
        {"spans": [[0, 240, onset], [9919, 10239, onset]]},
        {"spans": [[9920, 10200, ack], [9999, 10150, ""], [10559, 10879, ack]]},
    ]
    payload = {**training_cues.binding(), "pairs": {"turn-a": tracks}}
    path = tmp_path / "events.json"
    path.write_text(json.dumps(payload))
    labels = onset_training.align(tmp_path, path)
    first, second = (s + ".npz" for s in pair)
    np.testing.assert_array_equal(labels[first], [-1] * 31 + [3, -1, -1])
    np.testing.assert_array_equal(labels[second], [-1] * 33 + [4])
    sizes = dict.fromkeys((first, second, "b.npz", "b--1.npz"), 2)
    assert onset_training.subset(sizes, labels, 43) == {**sizes, first: 7}
    bank = np.eye(201, 128, dtype=np.float32)
    rows = rough_audio.windows(tmp_path, first, bank, 43, labels=labels[first])
    baseline = rough_audio.windows(tmp_path, first, bank, 43)
    for tagged, clean in zip(rows, baseline, strict=True):
        np.testing.assert_array_equal(tagged.audio, clean.audio)
        np.testing.assert_array_equal(tagged.logits, clean.logits)
        assert tagged.input_ids == clean.input_ids
    exposures = onset_training.repeat(rows)
    assert len({r.id for r in exposures}) == len(exposures) == 7
    assert sum(3 in r.labels[r.context :] for r in exposures) == 6
    with pytest.raises(ValueError, match="Unpaired"):
        onset_training.subset(sizes, {first: labels[first]}, 43)
    path.write_text(json.dumps({**payload, "pairs": {"held-out": tracks}}))
    with pytest.raises(ValueError, match="retained"):
        onset_training.align(tmp_path, path)
