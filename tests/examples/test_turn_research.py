"""Verify the experiment matrix and credential-free accelerator stages."""

import json
from pathlib import Path

import numpy as np
import pytest

from examples.turn_detection import research
from examples.turn_detection import series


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
    monkeypatch.setattr(series, "extend", lambda root: record("D+E", root))
    research.research(tmp_path, "b" * 64)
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
