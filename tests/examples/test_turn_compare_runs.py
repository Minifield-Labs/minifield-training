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
from minifield_training.core import json_io
from minifield_training.engine import training_run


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
    devices: list[tuple[int, str]] = []
    monkeypatch.setattr(
        training_run, "require_devices", lambda *a: devices.append(a)
    )
    result = compare_runs.compare(tmp_path, variant, platform="gpu")
    assert result["independent"] is None
    assert result["replay"]["actions"]["respond/matched"] == 1
    assert result["paths"]["test"] == path.relative_to(tmp_path).as_posix()
    assert result["decisions"]["correct"] == 43
    targets = tmp_path / "datasets/independent/teacher-labels"
    (targets / "test").mkdir(parents=True)
    hashes = {}
    for suffix, codes in (("", [1, 7]), ("--1", [3, 4])):
        key = "test/turn-" + "a" * 24 + suffix + ".npz"
        np.savez(
            targets / key,
            logits=np.eye(8, dtype=np.float32)[codes],
            decoded=np.asarray([0, 0], np.int32),
        )
        hashes[key] = json_io.digest_file(targets / key)
    files.write_json(targets / "manifest.json", hashes)
    folder = tmp_path / "evaluations/comparison" / variant
    monkeypatch.setattr(
        decisions, "measure", lambda *a: pytest.fail("Rerouted")
    )
    monkeypatch.setattr(train_data, "read", lambda *a, **k: ({"test": []}, "x"))
    monkeypatch.setattr(
        precision, "score", lambda *a: _trace(folder / "external.npz")
    )
    result = compare_runs.compare(
        tmp_path, variant, external=True, platform="gpu"
    )
    assert result["independent"]["corpora"]["turn"]["annotated"]["steps"] == 2
    decoded = result["independent_decoded"]["corpora"]["turn"]
    assert decoded["annotated"]["paired"]["teacher"] == 0
    assert decoded["annotated"]["paired"]["student"] == 1
    assert result["decoded_trace_sha256"] == result["sha256"]["external"]
    assert json.loads((folder / "metrics.json").read_bytes()) == result
    monkeypatch.setattr(precision, "score", lambda *a: pytest.fail("Rescored"))
    assert (
        compare_runs.compare(tmp_path, variant, external=True, platform="gpu")
        == result
    )
    legacy = {k: v for k, v in result.items() if "decoded" not in k}
    files.write_json(folder / "metrics.json", legacy)
    assert (
        compare_runs.compare(tmp_path, variant, external=True, platform="gpu")
        == result
    )
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="trace changed"):
        compare_runs.compare(tmp_path, variant, platform="gpu")
    assert devices == [(1, "gpu"), (1, "gpu")]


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


def test_native_cache_must_match_training_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject an explicit cache that differs from the selected trial."""
    files.write_json(
        tmp_path / "run.json",
        {"settings": {"steps": 32, "context": 8}, "data_sha256": "original"},
    )
    cache = tmp_path / "combined/features"

    def read(
        directory: Path, steps: int, context: int, *, mode: str
    ) -> tuple[dict[str, list[train_data.Window]], str]:
        assert (directory, steps, context, mode) == (cache, 32, 8, "lora")
        return {}, "changed"

    monkeypatch.setattr(train_data, "read", read)
    with pytest.raises(ValueError, match="differs from training"):
        compare_runs.native(
            tmp_path,
            tmp_path,
            "lora",
            tmp_path,
            tmp_path / "test.npz",
            cache=cache,
        )
    assert not (tmp_path / "test.npz").exists()
