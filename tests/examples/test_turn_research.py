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


def test_launcher_import_leaves_accelerator_free() -> None:
    """The launcher must import before a training child owns the TPU."""
    subprocess.run(
        [sys.executable, "-c", "import examples.turn_detection.research"],
        env={**os.environ, "JAX_PLATFORMS": "unavailable_for_launcher"},
        check=True,
    )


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
    extra = tmp_path / "datasets/independent/raw"
    extra.mkdir(parents=True)
    (extra / "manifest.json").write_text(
        json.dumps(
            {
                "evaluation_only": True,
                "source_counts": {"turn": 12, "processed": 12, "v2": 12},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "teacher-manifest.sha256").write_text(
        "a" * 64, encoding="utf-8"
    )
    calls: list[tuple[str, ...]] = []

    def record(*args: str | Path) -> None:
        calls.append(tuple(map(str, args)))

    monkeypatch.setattr(series, "invoke", record)
    monkeypatch.setattr(
        series,
        "extend",
        lambda root, platform: record("D+E", root, "--platform", platform),
    )
    partial = (
        tmp_path
        / "checkpoints/precision/qat-int4/training/checkpoints/step-00000002"
    )
    partial.mkdir(parents=True)
    (runs["C"] / "adapter").mkdir(parents=True)
    (runs["C"] / "adapter/model.safetensors").touch()
    research.research(tmp_path, "b" * 64, platform="gpu")
    for call in calls:
        if call[0] in ("train", "D+E", "precision", "compare_runs"):
            assert call[call.index("--platform") + 1] == "gpu"
    assert calls[0][0] == "train" and "64" in calls[0]
    assert calls[1][0] == "D+E"
    variants = ("bf16", "fp8", "int8", "int4", "qat-int4")
    assert [
        c[-2] for c in calls if c[0] == "precision" and c[-1] == "--test"
    ] == list(variants)
    assert calls[6][-4:] == ("qat-int4", "--max-steps", "2", "--trace-phases")
    assert all("--evaluation-only" in c for c in calls[8:11])
    assert [c[-2] for c in calls[11:] if c[-1] == "--external"] == [
        *"ABCDE",
        *variants,
    ]
    assert "--use-onsets" in calls[9]
    assert calls[-1] == ("report", "--root", str(tmp_path))
    saved = tmp_path / "evaluations/replay/A.json"
    assert json.loads(saved.read_bytes())["actions"]["action_accuracy"] == 1.0


def test_supplement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay only frozen models, after the main report exists."""
    with pytest.raises(ValueError, match="main comparison"):
        research.supplemental_test(tmp_path, "b" * 64)
    main = tmp_path / "evaluations/comparison/summary.json"
    main.parent.mkdir(parents=True)
    main.write_text("[]", encoding="utf-8")
    dest = tmp_path / "evaluations/challenge"
    dest.mkdir()
    data = tmp_path / "datasets/challenge/raw"
    data.mkdir(parents=True)
    (data / "manifest.json").write_text(
        json.dumps(
            dict(
                evaluation_only=True,
                source_counts={"turn": 24},
                challenge={"seed": 43},
            )
        ),
        encoding="utf-8",
    )
    (tmp_path / "teacher-manifest.sha256").write_text(
        "a" * 64, encoding="utf-8"
    )
    calls: list[tuple[str, ...]] = []

    def record(*args: str | Path) -> None:
        calls.append(tuple(map(str, args)))

    monkeypatch.setattr(series, "invoke", record)
    monkeypatch.setattr(challenge, "summary", lambda root: ["summary"])
    research.supplemental_test(tmp_path, "b" * 64, platform="gpu")
    assert all(c[c.index("--platform") + 1] == "gpu" for c in calls[3:])
    assert [c[0] for c in calls[:3]] == ["prepare", "prepare", "upper_cache"]
    assert all("--evaluation-only" in c for c in calls[:3])
    assert all(str(data) in c for c in calls[:3])
    assert [c[-1] for c in calls[3:] if c[0] == "challenge"] == [
        *"ABCDE",
        "bf16",
        "fp8",
        "int8",
        "int4",
        "qat-int4",
    ]
    assert json.loads((dest / "summary.json").read_bytes()) == ["summary"]
    assert "summary" in (dest / "report.md").read_text(encoding="utf-8")
