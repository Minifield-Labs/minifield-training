"""Offline tests for direct mel extraction and paired cache recovery."""

import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from examples.turn_detection import all_cache
from examples.turn_detection import all_corpora
from examples.turn_detection import audio_cache
from examples.turn_detection import prepare
from examples.turn_detection import series
from examples.turn_detection import train_data
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.models.d1_omni import audio

_PIN = "b" * 64
_RUNTIME = "c" * 64
_RECIPE = "fixture-bank"


@pytest.mark.parametrize("signal", ("ramp", "broadband"))
def test_mel_without_encoder(signal: str) -> None:
    """Exercise overlap trimming on the 129th step with a tiny speech tower."""
    pcm = np.linspace(-1, 1, 129 * 5120 + 240, dtype=np.float32)
    if signal == "broadband":
        rng = np.random.default_rng(43)
        pcm = rng.normal(0, 0.01, len(pcm)).astype(np.float32)
        pcm[128 * 5120 - 1 : 128 * 5120 + 1] = [-1, 1]
    filters = np.eye(201, 128, dtype=np.float32)
    weights = {
        key: jnp.zeros(shape, dtype=jnp.float32)
        for key, shape in audio.tiny_shapes(full=True).items()
    }
    expected = audio_cache.stages(weights, pcm, filters)[2]
    actual = audio_cache.mels(pcm, filters)
    assert actual.shape == (129, 32, 128)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(audio_cache.mels(pcm, filters), actual)


def test_impulse_at_seam() -> None:
    """Only 3 Hann frames can see a unit impulse 200 samples into step 129."""
    pcm = np.zeros(129 * 5120 + 240, dtype=np.float32)
    pcm[128 * 5120 + 200] = 1
    bank = np.eye(201, 128, dtype=np.float32)
    mel = audio_cache.mels(pcm, bank).reshape(-1, 128)
    seam = 128 * 32
    np.testing.assert_array_equal(mel[seam], np.ones(128, np.float32))
    active = np.flatnonzero(np.any(mel > -2, axis=1))
    np.testing.assert_array_equal(active, [seam - 1, seam, seam + 1])


class _Engine:
    """One reset and two distinct predictions per recording perspective."""

    turn_names = tuple(str(i) for i in range(8))
    report = {"passed": True, "manifest_sha256": _PIN}

    def __init__(self) -> None:
        self.calls = 0

    def reset(self) -> None:
        """Count separately initialized sessions."""
        self.calls += 1

    def infer_session(
        self, pcm: prepare.Samples, playing: np.typing.NDArray[np.bool_]
    ) -> list[SimpleNamespace]:
        """Define all stored fields using the known synthetic stream."""
        assert pcm.size == 10480 and playing.tolist() == [False, True]
        return [
            SimpleNamespace(
                chunk=i,
                ctx_chunk=i,
                logits=np.eye(8)[i].tolist(),
                aggregated_token=str(i),
                decoded_token=str(i),
                reset_due=None,
            )
            for i in range(2)
        ]


def setup_cache(root: Path, monkeypatch: pytest.MonkeyPatch) -> _Engine:
    """Install a synthetic teacher with canonical training and held-out data."""
    data = root / "datasets"
    raw = data / "all/raw"
    sessions = {}
    hashes = {}
    flags = np.array([False, True])
    for name in ("a", "b"):
        pair = {name: 1, name + "--1": 1}
        sessions[name] = dict(
            split="train", source="v2", steps=2, playing_steps=pair
        )
        for stem in pair:
            key = f"train/{stem}.npz"
            prepare.save_session(
                raw / key,
                "raw",
                {
                    "pcm": np.zeros(10480, np.float32),
                    "playing": flags,
                },
            )
            hashes[key] = json_io.digest_file(raw / key)
    files.write_json(
        raw / "manifest.json",
        {
            "training_only": True,
            "evaluation_only": False,
            "reverse": True,
            "steps": 8,
            "sessions": sessions,
            "raw_files": hashes,
            "items": {"v2": []},
        },
    )
    verify = all_corpora.verify

    def check(path: Path, sample: dict[str, Any], **kwargs: Any) -> None:
        assert kwargs == {"root": root, "verify_bytes": False}
        verify(path, sample, verify_bytes=False)

    monkeypatch.setattr(all_corpora, "verify", check)
    (root / "teacher-manifest.sha256").write_text(_PIN, encoding="utf-8")
    targets = root / "teacher-labels"
    identity = json_io.canonical([_PIN, _RUNTIME, "tpu-v1"])
    key = "train/original.npz"
    prepare.save_session(
        targets / key,
        json_io.canonical(["turn-v1", key, "digest", identity, 2]),
        {},
    )
    files.write_json(
        targets / "manifest.json", {key: json_io.digest_file(targets / key)}
    )
    originals = {}
    for split in ("test", "validation"):
        for i in range(6):
            key = f"{split}/{split}{i}.npz"
            path = data / "full" / key
            prepare.save_session(
                path,
                json_io.canonical(
                    ["turn-inputs-v1", "full", key, "abc", _RECIPE]
                ),
                {
                    "mode": np.asarray("full"),
                    "playing": flags,
                    "audio": np.zeros((2, 32, 128), np.float32),
                    "logits": np.eye(8, dtype=np.float32)[:2],
                },
            )
            originals[key] = json_io.digest_file(path)
    files.write_json(data / "full/manifest.json", originals)
    (root / "models").mkdir()
    (root / f"models/tpu_teacher-{_RUNTIME[:12]}.zip").touch()
    engine = _Engine()
    monkeypatch.setattr(prepare, "load_teacher", lambda *_: engine)
    monkeypatch.setattr(
        prepare, "mel_inputs", lambda: (np.eye(201, 128), _RECIPE)
    )
    return engine


def test_interrupted_holdout_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An incomplete staged holdout stays outside both output inventories."""
    engine = setup_cache(tmp_path, monkeypatch)
    folder = tmp_path / "datasets/all"

    def interrupt(_: Path, staged: Path) -> None:
        assert staged.parent.parent == folder
        staged.write_bytes(b"partial")
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", interrupt)
        with pytest.raises(InterruptedError):
            all_cache.stage(tmp_path, _RUNTIME)
    # Simulate a hard stop that skipped temporary directory cleanup.
    leftover = folder / "abandoned"
    leftover.mkdir()
    (leftover / "held.npz").write_bytes(b"partial")
    all_cache.stage(tmp_path, _RUNTIME, 1)
    assert engine.calls == 2


def test_limit_recovery_and_holdouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recover an interrupted receipt before publishing the complete cache."""
    engine = setup_cache(tmp_path, monkeypatch)
    folder = tmp_path / "datasets/all"
    all_cache.stage(tmp_path, _RUNTIME, 1)
    assert engine.calls == 2
    assert not (folder / "teacher-labels/manifest.json").exists()
    assert not (folder / "full/manifest.json").exists()
    pending = folder / "pending"
    pending.mkdir()
    (folder / "receipts/a.json").rename(pending / "receipt.json")
    all_cache.stage(tmp_path, _RUNTIME)
    assert engine.calls == 4
    assert not pending.exists()
    targets = train_data.verified_manifest(
        folder / "teacher-labels", train_only=True
    )
    assert len(targets) == 4
    result, _ = train_data.read(folder / "full", 32, 8, mode="full")
    assert [len(result[s]) for s in train_data.SPLITS] == [4, 6, 6]
    for row in result["train"]:
        np.testing.assert_array_equal(row.labels, [-1, -1])
        np.testing.assert_array_equal(row.logits, np.eye(8)[:2])
    for path in (tmp_path / "datasets/full").glob("*/*.npz"):
        copy = folder / "full" / path.parent.name / path.name
        assert path.read_bytes() == copy.read_bytes()
    all_cache.stage(tmp_path, _RUNTIME)
    assert engine.calls == 4
    (folder / "teacher-labels/train/a.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        all_cache.stage(tmp_path, _RUNTIME)


def test_guard_raw_and_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mismatched runtime and raw bytes must not enter inference."""
    engine = setup_cache(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="pins differ"):
        all_cache.stage(tmp_path, "d" * 64)
    raw = tmp_path / "datasets/all/raw"
    (raw / "train/b.npz").write_bytes(b"changed")
    all_cache.stage(tmp_path, _RUNTIME, 1)
    with pytest.raises(ValueError, match="Raw SHA-256"):
        all_cache.stage(tmp_path, _RUNTIME)
    assert engine.calls == 2


def test_parent_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """The parent installs the memory guard and forwards the pair cap."""
    commands: list[tuple[str | Path, ...]] = []
    monkeypatch.setenv("TURN_MAX_RSS_GIB", "35")
    monkeypatch.delenv("TURN_MAX_RSS_GIB")
    monkeypatch.setattr(series, "invoke", lambda *args: commands.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cache",
            "--root",
            "/fixture",
            "--max-recordings",
            "2",
            "--runtime-sha256",
            _RUNTIME,
        ],
    )
    all_cache.main()
    assert os.environ["TURN_MAX_RSS_GIB"] == "35"
    assert commands == [
        (
            "all_cache",
            "--child",
            "--root",
            Path("/fixture"),
            "--runtime-sha256",
            _RUNTIME,
            "--max-recordings",
            "2",
        )
    ]
