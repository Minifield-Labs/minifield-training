"""Synthetic paired subtypes, missing support and immutable challenge replay."""

import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from examples.turn_detection import challenge
from examples.turn_detection import extra_corpora
from examples.turn_detection import precision
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.engine import training_run

_KINDS = (
    "Floor-taking Competitive Interruption",
    "Floor-taking Cooperative Interruption",
    "Acknowledgement Backchannel",
    "Continuer Backchannel",
)


def _sample(data: Path, patch: pytest.MonkeyPatch) -> Path:
    for name in ("raw", "onsets", "teacher-labels/test"):
        (data / name).mkdir(parents=True)
    names = [f"turn-{i:024x}" for i in range(24)]
    sessions = names + [k + "--1" for k in names]
    metadata = {
        key: {"stratum": "competitive" if i < 12 else "cooperative"}
        for i, key in enumerate(names)
    }
    files.write_json(data / "raw/manifest.json", {"sessions": metadata})
    cues = {}
    labels = {}
    hashes = {}
    scores = np.eye(8, dtype=np.float32)
    raw = scores[[3, 4, 4, 0]]
    student = scores[[3, 3, 0, 4]]
    for i, stem in enumerate(sessions):
        rare = i % 24 < 2
        labels[stem] = np.array([3, 3, 4, 4 if rare else -1], np.int32)
        cues[stem] = {
            "events": [
                {"step": k if k < 3 or rare else None, "kind": kind}
                for k, kind in enumerate(_KINDS)
            ]
        }
        key = f"test/{stem}.npz"
        path = data / "teacher-labels" / key
        np.savez(path, logits=raw, decoded=np.array([0, 3, 4, 4], np.int32))
        hashes[key] = json_io.digest_file(path)
    files.write_json(data / "teacher-labels/manifest.json", hashes)
    files.write_json(data / "onsets/labels.json", cues)
    patch.setattr(extra_corpora, "onsets", lambda _: labels)
    trace = data / "fixture.npz"
    np.savez(
        trace,
        sessions=np.asarray(sessions),
        offsets=np.arange(49) * 4,
        playing=np.ones(192, bool),
        labels=np.concatenate(list(labels.values())),
        teacher_logits=np.tile(raw, (48, 1)),
        student_logits=np.tile(student, (48, 1)),
    )
    return trace


def test_fixed_quotas() -> None:
    """Each bootstrap draw keeps the quotas even for interleaved records."""
    policy = {"seed": 43, "draws": 2000, "strata": ["a", "b"] * 12}
    weights = challenge.resample(policy)
    assert weights.shape == (2000, 24)
    assert np.all(weights[:, ::2].sum(1) == 12)
    assert np.all(weights[:, 1::2].sum(1) == 12)
    assert not np.array_equal(weights[:, ::2], weights[:, 1::2])


def test_challenge_subtypes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Count both roles in each cluster and retain off-class errors."""
    path = _sample(tmp_path, monkeypatch)
    sections = challenge.measure(path, tmp_path)["groups"]
    first, second, ack, rare = [sections[k] for k in _KINDS]
    assert first["raw"]["both_correct"] == 48
    assert second["decoded"]["both_correct"] == 48
    assert second["raw"]["student_only"] == 48
    assert ack["decoded"]["teacher_only"] == 48
    assert rare["conversations"] == 2 and rare["steps"] == 4
    assert rare["raw"]["student_minus_teacher_ci95"] is None
    assert sections["Interruption"]["steps"] == 96
    assert sections["Backchannel"]["steps"] == 52
    pooled = sections["Pooled"]
    assert pooled["teacher_hits"] == 96
    assert pooled["decoded_hits"] == 100
    assert pooled["student_hits"] == 100
    assert pooled["steps"] == 148 and pooled["conversations"] == 24
    assert pooled["decoded"]["student_minus_teacher_ci95"] == [0, 0]
    with np.load(path, allow_pickle=False) as loaded:
        changed = dict(loaded)
    changed["labels"][0] = -1
    np.savez(path, allow_pickle=False, **changed)
    with pytest.raises(ValueError, match="onset labels"):
        challenge.measure(path, tmp_path)


@pytest.mark.parametrize("step", [-1, 4, 1, None, False])
def test_local_cue_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: int | None
) -> None:
    """Reject out-of-session, repeated and missing steps on the scored copy."""
    trace = _sample(tmp_path, monkeypatch)
    path = tmp_path / "onsets/labels.json"
    rows = json.loads(path.read_bytes())
    rows["turn-" + "0" * 24]["events"][0]["step"] = step
    files.write_json(path, rows)
    with pytest.raises(ValueError, match="timing mismatch|annotation coverage"):
        challenge.measure(trace, tmp_path)


def test_wrong_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Matching stratum counts alone can't identify the sampled pairs."""
    trace = _sample(tmp_path, monkeypatch)
    path = tmp_path / "raw/manifest.json"
    rows = json.loads(path.read_bytes())["sessions"]
    rows["turn-" + "a" * 24] = rows.pop("turn-" + "0" * 24)
    files.write_json(path, {"sessions": rows})
    with pytest.raises(ValueError, match="inventory"):
        challenge.measure(trace, tmp_path)


def test_challenge_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume without rerunning inference and reject changed trace bytes."""
    fixture = _sample(tmp_path / "datasets/challenge", monkeypatch)
    monkeypatch.setattr(challenge, "VARIANTS", ("A",))
    monkeypatch.setattr(challenge, "_inputs", lambda *a: {"variant": "A"})
    monkeypatch.setattr(train_data, "read", lambda *a, **k: ({"test": []}, "x"))
    tiny = train_model.tiny(mode="full")
    monkeypatch.setattr(train_model, "load", lambda *a, **k: tiny)

    def fake(*args: object) -> None:
        directory = args[-2]
        assert isinstance(directory, Path)
        shutil.copyfile(fixture, directory / "test.npz")
        files.write_json(directory / "test.json", {})

    monkeypatch.setattr(precision, "score", fake)
    devices: list[tuple[int, str]] = []
    monkeypatch.setattr(
        training_run, "require_devices", lambda *a: devices.append(a)
    )
    report = challenge.run(tmp_path, "A", platform="gpu")
    monkeypatch.setattr(precision, "score", lambda *a: pytest.fail("Rescored"))
    assert challenge.run(tmp_path, "A", platform="gpu") == report
    assert devices == [(1, "gpu")]
    folder = tmp_path / "evaluations/challenge/A"
    assert json.loads((folder / "metrics.json").read_bytes()) == report
    blocks = challenge.summary(tmp_path)
    assert all(len(block) <= 450 for block in blocks)
    assert "148 cues in 24 conversations" in "\n".join(blocks)
    with monkeypatch.context() as patch:
        patch.setattr(challenge, "VARIANTS", ("A", "B"))
        other = json.loads((folder / "metrics.json").read_bytes())
        other["groups"]["Pooled"]["teacher_hits"] += 1
        patch.setattr(
            challenge, "_read", lambda _, name: report if name == "A" else other
        )
        patch.setattr(
            challenge,
            "measure",
            lambda path, _: report if path.parent.name == "A" else other,
        )
        with pytest.raises(ValueError, match="reference differs"):
            challenge.summary(tmp_path)
    (folder / "test.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="trace changed"):
        challenge.run(tmp_path, "A")
