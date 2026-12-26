"""CPU tests of staged teacher inference, cache integrity and handoff."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from examples.turn_detection import audio_cache
from examples.turn_detection import extra_corpora
from examples.turn_detection import prepare
from examples.turn_detection import train_data
from examples.turn_detection import upper_cache
from minifield_training.core import json_io


class _Engine:
    """Record input boundaries and simulate a context reset."""

    turn_names = tuple(str(i) for i in range(8))

    def __init__(self) -> None:
        self.history: list[list[tuple[int, bool]]] = []

    def reset(self) -> None:
        """Start an independent stream."""
        self.history.append([])

    def infer_session(
        self, wave: prepare.Samples, flags: np.typing.NDArray[np.bool_]
    ) -> list[SimpleNamespace]:
        """Expose the same complete horizon through the batched interface."""
        results = []
        start = 0
        for i, flag in enumerate(flags):
            end = (i + 1) * 5120 + 240
            results.append(self.step(wave[start:end], playing=bool(flag)))
            start = end
        assert start == wave.size
        return results

    def step(self, pcm: prepare.Samples, *, playing: bool) -> SimpleNamespace:
        """Return a predictable result from the current chunk only."""
        row = self.history[-1]
        k = len(row)
        assert isinstance(playing, bool)
        assert pcm[0] == (5120 * k + 240 if k else 0)
        row.append((len(pcm), playing))
        return SimpleNamespace(
            chunk=k,
            ctx_chunk=k + 4,
            logits=[float(k)] * 8,
            aggregated_token="2",
            decoded_token="1",
            reset_due=SimpleNamespace(reason="quiet", prefix="0")
            if k
            else None,
        )


def _raw(root: Path) -> Path:
    raw = root / "raw"
    sessions = {}
    for split in train_data.SPLITS:
        (raw / split).mkdir(parents=True)
        name = f"session-{split}"
        np.savez(
            raw / split / f"{name}.npz",
            pcm=np.arange(5120 * 3 + 240, dtype=np.float32),
            playing=np.array([False, True, True]),
        )
        sessions[name] = {"split": split, "playing_steps": {name: 2}}
    (raw / "manifest.json").write_text(
        json.dumps({"sessions": sessions}), encoding="utf-8"
    )
    return raw


def test_staged_handoff(tmp_path: Path) -> None:
    """Smoke limits, resets, labels and input identity survive a restart."""
    raw = _raw(tmp_path)
    targets = tmp_path / "targets"
    engine = _Engine()
    for _ in range(2):
        prepare.run(raw, targets, "pin", engine=engine, steps=2, limit=1)
    assert engine.history == [[(5360, False), (5120, True)]] * 3
    with np.load(
        targets / "train/session-train.npz", allow_pickle=False
    ) as data:
        np.testing.assert_array_equal(data["ctx_chunk"], [4, 5])
        np.testing.assert_array_equal(data["reset_reason"], ["", "quiet"])
        np.testing.assert_array_equal(data["reset_prefix"], [-1, 0])
        np.testing.assert_array_equal(data["decoded"], [1, 1])
        np.testing.assert_array_equal(data["aggregated"], [2, 2])
    with pytest.raises(ValueError, match="Cache inputs changed"):
        prepare.run(raw, targets, "pin", engine=engine)

    def encode(pcm: prepare.Samples) -> prepare.Samples:
        assert pcm.size == 5120 * 2 + 240
        return np.ones((2, 4, 768), np.float32)

    features = tmp_path / "features"
    prepare.run(
        raw,
        targets,
        "pin",
        features=features,
        encode=encode,
        recipe="v1",
        steps=2,
    )
    rows, _ = train_data.read(features, steps=2, context=0)
    result = rows["train"][0]
    assert result.input_ids == (0, 1)
    np.testing.assert_array_equal(result.labels, [-1, -1])
    np.testing.assert_array_equal(result.logits, [[0.0] * 8, [1.0] * 8])
    with pytest.raises(ValueError, match="Cache inputs changed"):
        prepare.run(
            raw,
            targets,
            "pin",
            features=features,
            encode=encode,
            recipe="v2",
            steps=2,
        )
    (targets / "test/session-test.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare.run(raw, targets, "pin", engine=engine, steps=2)


def test_failed_session_write(tmp_path: Path) -> None:
    """A rejected array leaves no partial session for a restart to reuse."""
    path = tmp_path / "train/session.npz"
    with pytest.raises(ValueError, match="Object arrays cannot be saved"):
        prepare.save_session(path, "pin", {"audio": np.array([None])})
    assert not list(path.parent.iterdir())


def test_partial_resume(tmp_path: Path) -> None:
    """Only the interrupted session must replay, with no partial manifest."""
    raw = _raw(tmp_path)
    targets = tmp_path / "targets"
    broken = raw / "test/session-test.npz"
    original = broken.read_bytes()
    np.savez(broken, pcm=np.zeros(5120, np.float32), playing=np.array([False]))
    engine = _Engine()
    with pytest.raises(ValueError, match="Invalid recording"):
        prepare.run(raw, targets, "pin", engine=engine)
    assert not (targets / "manifest.json").exists()
    assert len(engine.history) == 2
    broken.write_bytes(original)
    prepare.run(raw, targets, "pin", engine=engine)
    assert len(engine.history) == 3
    assert len(train_data.verified_manifest(targets)) == 3
    with pytest.raises(ValueError, match="Cache inputs changed"):
        prepare.run(raw, targets, "new-pin", engine=engine)


def test_teacher_rejects_unverified_archive(tmp_path: Path) -> None:
    """Refuse a changed private package before importing anything."""
    archive = tmp_path / "teacher.zip"
    archive.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="Unverified teacher"):
        prepare.load_teacher(tmp_path, "pin", archive, "0" * 64)


def _training_sample(root: Path) -> Path:
    raw = _raw(root)
    for split in ("validation", "test"):
        (raw / split / f"session-{split}.npz").unlink()
    key = "train/session-train.npz"
    path = raw / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["training_only"] = True
    manifest["raw_files"] = {key: json_io.digest_file(raw / key)}
    manifest["sessions"] = {
        "session-train": manifest["sessions"]["session-train"]
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return raw


@pytest.mark.parametrize("train_only", [False, True])
def test_intermediate_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, train_only: bool
) -> None:
    """Match saved pre-projector vectors before publishing any new inputs."""
    raw = _training_sample(tmp_path) if train_only else _raw(tmp_path)
    features = tmp_path / "features"
    targets = tmp_path / "targets"
    upper = tmp_path / "upper"
    full = tmp_path / "full"
    prepare.run(raw, targets, "pin", engine=_Engine(), train_only=train_only)
    expected = np.ones((3, 4, 768), np.float32)
    prepare.run(
        raw,
        targets,
        "pin",
        features=features,
        encode=lambda _: expected,
        recipe="v1",
        train_only=train_only,
    )
    monkeypatch.setattr(prepare, "encoder_inputs", lambda _: ({}, None, "v1"))
    mel = np.ones((3, 32, 128), np.float32)
    final = np.zeros_like(expected)
    monkeypatch.setattr(
        audio_cache, "stages", lambda *_: (final, 2 * expected, mel)
    )
    with pytest.raises(AssertionError):
        upper_cache.run(
            tmp_path, raw, features, upper, full, train_only=train_only
        )
    assert not (upper / "manifest.json").exists()
    final[:] = expected
    for _ in range(2):
        upper_cache.run(
            tmp_path, raw, features, upper, full, train_only=train_only
        )
    for mode, root, vectors in (
        ("upper", upper, 2 * expected),
        ("full", full, mel),
    ):
        keys = train_data.verified_manifest(root, train_only=train_only)
        assert len(keys) == (1 if train_only else 3)
        with np.load(
            root / "train/session-train.npz", allow_pickle=False
        ) as saved:
            np.testing.assert_array_equal(saved["audio"], vectors)
            assert saved["mode"].item() == mode
            np.testing.assert_array_equal(saved["playing"], [False, True, True])
    with pytest.raises(ValueError, match="separate"):
        upper_cache.run(tmp_path, raw, features, upper, upper)


def test_evaluation_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Require deliberate opt-in for a cache with held-out recordings only."""
    raw = _raw(tmp_path)
    for split in ("train", "validation"):
        (raw / split / f"session-{split}.npz").unlink()
    manifest = {
        "evaluation_only": True,
        "sessions": {
            "session-test": {
                "split": "test",
                "playing_steps": {"session-test": 2},
            }
        },
    }
    (raw / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    targets = tmp_path / "targets"
    features = tmp_path / "features"
    with pytest.raises(ValueError, match="evaluation policy"):
        prepare.run(raw, targets, "pin", engine=_Engine())
    prepare.run(raw, targets, "pin", engine=_Engine(), evaluation_only=True)
    with pytest.raises(ValueError, match="evaluation feature"):
        prepare.run(
            raw,
            targets,
            "pin",
            engine=_Engine(),
            evaluation_only=True,
            use_onsets=True,
        )

    def onsets(
        directory: Path, *, verify_raw: bool
    ) -> dict[str, np.typing.NDArray[np.int32]]:
        assert verify_raw and directory == tmp_path
        return {"session-test": np.array([-1, 3, 4], np.int32)}

    monkeypatch.setattr(extra_corpora, "onsets", onsets)
    prepare.run(
        raw,
        targets,
        "pin",
        features=features,
        encode=lambda _: np.ones((3, 4, 768), np.float32),
        recipe="v1",
        evaluation_only=True,
        use_onsets=True,
    )
    with pytest.raises(ValueError, match="required split"):
        train_data.read(features, 3, 0)
    data, _ = train_data.read(features, 3, 0, evaluation_only=True)
    assert list(data) == ["test"] and len(data["test"]) == 1
    np.testing.assert_array_equal(data["test"][0].labels, [-1, 3, 4])


def test_explicit_training_policy(tmp_path: Path) -> None:
    """Reject conflicting flags, stale files and misidentified recordings."""
    parser = argparse.ArgumentParser()
    prepare.cache_flags(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--evaluation-only", "--train-only"])
    raw = _training_sample(tmp_path)
    targets = tmp_path / "targets"
    engine = _Engine()
    with pytest.raises(ValueError, match="training policy"):
        prepare.run(raw, targets, "pin", engine=engine)
    with pytest.raises(ValueError, match="evaluation feature"):
        prepare.run(
            raw, targets, "pin", engine=engine, train_only=True, use_onsets=True
        )
    path = raw / "manifest.json"
    manifest = json.loads(path.read_bytes())
    for flag in (False, 1):
        manifest["training_only"] = flag
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="training policy"):
            prepare.run(raw, targets, "pin", engine=engine, train_only=True)
    manifest["training_only"] = True
    record = manifest["sessions"]["session-train"]
    record["split"] = "validation"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="training recordings"):
        prepare.run(raw, targets, "pin", engine=engine, train_only=True)
    record["split"] = "train"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    (raw / "train/session-train.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare.run(raw, targets, "pin", engine=engine, train_only=True)
    assert not engine.history
