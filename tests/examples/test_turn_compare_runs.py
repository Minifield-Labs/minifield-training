"""Synthetic held-out replay and comparison resume coverage."""

import json
from pathlib import Path

import numpy as np
import pytest

from examples.turn_detection import compare_runs
from examples.turn_detection import compressed
from examples.turn_detection import decisions
from examples.turn_detection import precision
from examples.turn_detection import series
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.artifacts import files


def _trace(path: Path) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    logits = np.eye(8, dtype=np.float32)[[1, 7, 3, 4]]
    np.savez(
        path,
        teacher_logits=logits,
        student_logits=logits,
        playing=np.asarray([False, False, True, True]),
        labels=np.asarray([-1, -1, 3, 4]),
        offsets=np.asarray([0, 2, 4]),
        sessions=np.asarray(["turn-" + "a" * 24, "turn-" + "a" * 24 + "--1"]),
    )


@pytest.mark.parametrize("variant", ["A", "B", "int4"])
def test_incremental_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """Keep test predictions and extend only the missing external split."""
    if variant == "int4":
        run = tmp_path / "checkpoints/precision/int4"
        descriptor = run / "model/manifest.json"
        path = run / "evaluations/test.npz"
    else:
        run = series.paths(tmp_path)["B"]
        descriptor = run / (
            "run.json" if variant == "A" else "adapter/config.json"
        )
        stem = "base" if variant == "A" else "adapted"
        path = run / "evaluations" / f"{stem}-test.npz"
    descriptor.parent.mkdir(parents=True)
    files.write_json(descriptor, {"revision": 1})
    _trace(path)
    loaded = train_model.tiny(mode="full")
    monkeypatch.setattr(train_model, "load", lambda *a, **kw: loaded)
    monkeypatch.setattr(compressed, "load_winner", lambda *a: loaded)
    monkeypatch.setattr(precision, "load_export", lambda *a: loaded)
    monkeypatch.setattr(decisions, "measure", lambda *a: {"correct": 43})
    result = compare_runs.compare(tmp_path, variant)
    assert result["independent"] is None
    assert result["replay"]["actions"]["respond/matched"] == 1
    assert result["paths"]["test"] == path.relative_to(tmp_path).as_posix()
    assert result["decisions"]["correct"] == 43
    folder = tmp_path / "evaluations/comparison" / variant
    monkeypatch.setattr(
        decisions, "measure", lambda *a: pytest.fail("Rerouted")
    )
    monkeypatch.setattr(train_data, "read", lambda *a, **k: ({"test": []}, "x"))
    monkeypatch.setattr(
        precision, "score", lambda *a: _trace(folder / "external.npz")
    )
    result = compare_runs.compare(tmp_path, variant, external=True)
    assert result["independent"]["corpora"]["turn"]["annotated"]["steps"] == 2
    assert json.loads((folder / "metrics.json").read_bytes()) == result
    monkeypatch.setattr(precision, "score", lambda *a: pytest.fail("Rescored"))
    assert compare_runs.compare(tmp_path, variant, external=True) == result
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="trace changed"):
        compare_runs.compare(tmp_path, variant)


@pytest.mark.parametrize("variant", ["C", "D", "E"])
def test_selected_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """Score fresh test traces from each native input type."""
    run = series.paths(tmp_path)[variant]
    descriptor = run / (
        "selected.json" if variant == "E" else "adapter/config.json"
    )
    descriptor.parent.mkdir(parents=True)
    files.write_json(descriptor, {"revision": 1})
    settings = {"rows": 1, "steps": 3, "context": 1}
    files.write_json(
        run / "run.json", {"data_sha256": "data", "settings": settings}
    )
    mode = {"C": "lora", "D": "upper", "E": "full"}[variant]
    loaded = train_model.tiny(mode="full")
    monkeypatch.setattr(train_model, "load", lambda *a, **kw: loaded)
    monkeypatch.setattr(compressed, "load_winner", lambda *a: loaded)
    monkeypatch.setattr(
        compressed, "load_adapter", lambda *a: (dict(loaded[2]), 64.0)
    )
    monkeypatch.setattr(compressed, "merge", lambda *a: loaded[2])
    monkeypatch.setattr(decisions, "measure", lambda *a: {"correct": 43})
    cache = train_data.tiny(1, mode=mode)
    monkeypatch.setattr(train_data, "read", lambda *a, **kw: (cache, "data"))
    original = train_data.batches
    monkeypatch.setattr(
        train_data, "batches", lambda r, s, w, **k: original(r, s, 8, **k)
    )
    result = compare_runs.compare(tmp_path, variant)
    assert result["replay"]["agreement"]["steps"] == 7
    assert (run / "evaluations/adapted-test.npz").is_file()
