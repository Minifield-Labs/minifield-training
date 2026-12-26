"""Verify the experiment matrix and credential-free accelerator stages."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from examples.turn_detection import challenge
from examples.turn_detection import research
from examples.turn_detection import series
from tests.examples import test_turn_series as series_test

_PACKED = ("bf16", "fp8", "int8", "int4", "qat-int4")
_MODELS = (*"ABCDE", *_PACKED)


def test_launcher_import_leaves_accelerator_free() -> None:
    """The launcher must import before a training child owns the TPU."""
    subprocess.run(
        [sys.executable, "-c", "import examples.turn_detection.research"],
        env={**os.environ, "JAX_PLATFORMS": "unavailable_for_launcher"},
        check=True,
    )


def _cohort(root: Path, cohort: str) -> Path:
    raw = root / "datasets" / cohort / "raw"
    raw.mkdir(parents=True)
    manifest: dict[str, object] = {"evaluation_only": True}
    if cohort == "challenge":
        manifest.update(source_counts={"turn": 24}, challenge={"seed": 43})
    else:
        manifest.update(source_counts={"turn": 12, "processed": 12, "v2": 12})
    (raw / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "teacher-manifest.sha256").write_text("a" * 64, encoding="utf-8")
    return raw


def _check_preparation(calls: list[tuple[str, ...]], raw: Path) -> None:
    teacher, features, convert = calls
    assert teacher[:2] == ("prepare", "teacher")
    assert features[:2] == ("prepare", "features")
    assert convert[0] == "upper_cache"
    assert ["--use-onsets" in c for c in calls] == [False, True, False]
    for call in calls:
        assert "--evaluation-only" in call and "--train-only" not in call
        assert call[call.index("--raw") + 1] == str(raw)


def test_research(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Training cannot read the held-out labels used for external scoring."""
    runs = series.paths(tmp_path)
    folder = runs["B"] / "evaluations"
    folder.mkdir(parents=True)
    for name in ("base-test", "adapted-test"):
        np.savez(
            folder / f"{name}.npz",
            teacher_logits=np.eye(8),
            student_logits=np.eye(8),
            sessions=["session"],
            offsets=[0, 8],
            playing=np.ones(8, dtype=bool),
        )
    raw = _cohort(tmp_path, "independent")
    calls = series_test.capture_runs(tmp_path, monkeypatch)
    partial = (
        tmp_path
        / "checkpoints/precision/qat-int4/training/checkpoints/step-00000002"
    )
    partial.mkdir(parents=True)
    (runs["C"] / "adapter").mkdir(parents=True)
    (runs["C"] / "adapter/model.safetensors").touch()
    research.research(tmp_path, "b" * 64, platform="gpu")
    training = [c for c in calls if c[0] == "train"]
    assert "64" in training[0]
    assert [Path(c[c.index("--data") + 1]) for c in training] == [
        tmp_path / "datasets" / name
        for name in ("features", "upper", "upper", "full", "full")
    ]
    packed = [c for c in calls if c[0] == "precision"]
    assert [c[-2] for c in packed if c[-1] == "--test"] == list(_PACKED)
    assert packed[-2][-4:] == ("qat-int4", "--max-steps", "2", "--trace-phases")
    for call in packed:
        assert (
            Path(call[call.index("--data") + 1]) == tmp_path / "datasets/full"
        )
        assert [
            (call[i + 1], Path(call[i + 2]))
            for i, arg in enumerate(call)
            if arg == "--candidate"
        ] == [
            ("lora", runs["B"]),
            ("lora", runs["C"]),
            ("upper", runs["D"]),
            ("full", runs["E"]),
        ]
    for call in training + packed:
        assert "--extra" not in call
        assert not any(
            {"independent", "challenge"} & set(Path(arg).parts) for arg in call
        )
    for call in calls:
        if call[0] in ("train", "precision", "compare_runs"):
            assert call[call.index("--platform") + 1] == "gpu"
    start = next(i for i, call in enumerate(calls) if call[0] == "prepare")
    _check_preparation(calls[start : start + 3], raw)
    assert [(c[0], *c[-2:]) for c in calls[start + 3 : -1]] == [
        ("compare_runs", name, "--external") for name in _MODELS
    ]
    assert calls[-1] == ("report", "--root", str(tmp_path))
    saved = tmp_path / "evaluations/replay/A.json"
    assert json.loads(saved.read_bytes())["actions"]["action_accuracy"] == 1.0

    (partial / "manifest.json").touch()
    for name in ("teacher-labels", "features", "full"):
        folder = raw.parent / name
        folder.mkdir()
        (folder / "manifest.json").touch()
    calls.clear()
    research.research(tmp_path, "b" * 64)
    assert [c[0] for c in calls] == [
        *(["precision"] * len(_PACKED)),
        *(["compare_runs"] * len(_MODELS)),
        "report",
    ]
    assert [c[-2:] for c in calls[: len(_PACKED)]] == [
        (name, "--test") for name in _PACKED
    ]


def test_supplement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay only frozen models, after the main report exists."""
    with pytest.raises(ValueError, match="main comparison"):
        research.supplemental_test(tmp_path, "b" * 64)
    main = tmp_path / "evaluations/comparison/summary.json"
    main.parent.mkdir(parents=True)
    main.write_text("[]", encoding="utf-8")
    dest = tmp_path / "evaluations/challenge"
    dest.mkdir()
    raw = _cohort(tmp_path, "challenge")
    calls = series_test.capture_runs(tmp_path, monkeypatch)
    monkeypatch.setattr(challenge, "summary", lambda root: ["summary"])
    research.supplemental_test(tmp_path, "b" * 64, platform="gpu")
    _check_preparation(calls[:3], raw)
    assert calls[3:] == [
        (
            "challenge",
            "--root",
            str(tmp_path),
            "--platform",
            "gpu",
            "--variant",
            name,
        )
        for name in _MODELS
    ]
    assert json.loads((dest / "summary.json").read_bytes()) == ["summary"]
    assert "summary" in (dest / "report.md").read_text(encoding="utf-8")
