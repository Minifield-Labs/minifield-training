"""Selection and resumption of a single validation-only challenger."""

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

from examples.turn_detection import challenge
from examples.turn_detection import compare_runs
from examples.turn_detection import decisions
from examples.turn_detection import finalist
from examples.turn_detection import precision
from examples.turn_detection import series
from examples.turn_detection import teacher_trace
from examples.turn_detection import train_data
from examples.turn_detection import tuning
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.engine import training_run

_REVISION = "a" * 40
_TRIALS = ["lr32", "expanded32"]
_PACKED = "checkpoints/tuning/finalist/precision"
_REPORT = "evaluations/tuning/finalist"


def _write(path: Path, data: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    files.write_json(path, data)
    return json_io.digest_file(path)


def _trace(path: Path, *, shift: int = 0, change: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    eye = np.eye(8, dtype=np.float32)
    playing = np.ones(8, np.bool_)
    playing[0] = not change
    np.savez(
        path,
        sessions=np.asarray(["turn-" + "a" * 24 + s for s in ("", "--1")]),
        offsets=np.array([0, 4, 8]),
        labels=np.full(8, -1, np.int32),
        teacher_logits=eye,
        student_logits=np.roll(eye, shift, axis=0),
        playing=playing,
    )


def _fixture(
    root: Path, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def verify(*args: object, **options: object) -> None:
        assert options["verify_only"] is True
        assert args[0] == root

    monkeypatch.setattr(tuning, "tune", verify)
    original = _write(
        root / "datasets/full/manifest.json", {"cohort": "original"}
    )
    _write(scratch / "full/manifest.json", {"cohort": "expanded"})
    runs = series.paths(root)
    _trace(runs["B"] / "evaluations/base-validation.npz", shift=1)
    _write(
        runs["B"] / "evaluations/base-validation.json",
        {"agreement/macro_f1": 0},
    )
    candidates = []
    for name, run in runs.items():
        if name == "E":
            _write(run / "selected.json", {"selected_step": 2})
            descriptor = run / "checkpoints/step-00000002/manifest.json"
        else:
            descriptor = run / "adapter/config.json"
        candidates.append(
            {
                "mode": {"E": "full", "D": "upper"}.get(name, "lora"),
                "step": 2,
                "agreement/macro_f1": 1.0,
                "checkpoint_sha256": _write(
                    descriptor, {"step": 2, "name": name}
                ),
            }
        )
        _trace(run / "evaluations/validation-00000002.npz")
    _write(
        root / "checkpoints/precision/selection.json",
        {
            "candidates": candidates,
            "selected": candidates[0],
            "data_sha256": original,
        },
    )
    for name in _TRIALS:
        run = root / "checkpoints/tuning" / name
        sha = _write(run / "adapter/config.json", {"step": 3})
        _trace(
            run / "evaluations/validation-00000003.npz",
            shift=int(name == "lr32"),
        )
        _write(
            root / f"evaluations/tuning/{name}.json",
            {"export": {"selected_step": 3, "adapter_sha256": sha}},
        )


def test_freeze_before_any_held_out_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank by the validation traces with no test or challenge inputs."""
    root, scratch = tmp_path / "experiment", tmp_path / "scratch"
    _fixture(root, scratch, monkeypatch)
    first = finalist.freeze(root, _TRIALS, _REVISION, combined=scratch)
    assert first["selected"] == "expanded32"
    assert first["ranking"] == ["B", "C", "D", "E", "expanded32", "A", "lr32"]
    assert first == finalist.freeze(root, _TRIALS, _REVISION, combined=scratch)
    with pytest.raises(ValueError, match="selection changed"):
        finalist.freeze(root, _TRIALS[::-1], _REVISION, combined=scratch)
    _trace(
        series.paths(root)["C"] / "evaluations/validation-00000002.npz",
        change=True,
    )
    with pytest.raises(ValueError, match="timeline"):
        finalist.freeze(root, _TRIALS, _REVISION, combined=scratch)


def _baseline(root: Path) -> None:
    run = series.paths(root)["B"]
    descriptor = run / "adapter/config.json"
    keys = {
        "test": run / "evaluations/adapted-test.npz",
        "external": root / "evaluations/comparison/B/external.npz",
    }
    for trace in keys.values():
        _trace(trace)
    _write(
        root / "evaluations/comparison/B/metrics.json",
        {
            "source": {
                "variant": "B",
                "descriptor": descriptor.relative_to(root).as_posix(),
                "sha256": json_io.digest_file(descriptor),
                "model": "models/d1-omni",
            },
            "decisions": {"suite_sha256": "suite"},
            "paths": {
                k: p.relative_to(root).as_posix() for k, p in keys.items()
            },
            "sha256": {k: json_io.digest_file(p) for k, p in keys.items()},
            "external_cache_sha256": "cache",
        },
    )
    _write(root / "teacher-labels/manifest.json", {})
    manifests = {}
    for cohort in ("independent", "challenge"):
        for part in ("full", "onsets", "teacher-labels", "raw"):
            manifests[part] = _write(
                root / f"datasets/{cohort}/{part}/manifest.json", {}
            )
    path = root / "evaluations/challenge/B/test.npz"
    _trace(path)
    _write(
        path.parent / "metrics.json",
        {
            "inputs": {"manifests": manifests},
            "sha256": {"test.npz": json_io.digest_file(path)},
        },
    )


def _export(root: Path, name: str, cache: Path) -> None:
    output = root / _PACKED
    run = root / "checkpoints/tuning/expanded32"
    entry = {
        "mode": "lora",
        "step": 3,
        "agreement/macro_f1": 1.0,
        "checkpoint_sha256": json_io.digest_file(run / "adapter/config.json"),
    }
    selection = _write(
        output / "selection.json",
        {
            "selected": entry,
            "candidates": [entry],
            "data_sha256": json_io.digest_file(cache / "full/manifest.json"),
        },
    )
    folder = output / name
    shard = _write(folder / "model/weights", {})
    digest = _write(
        folder / "model/manifest.json",
        {
            "metadata": {"variant": name, "selection_sha256": selection},
            "shards": {"weights": shard},
        },
    )
    _write(
        folder / "summary.json",
        {
            "manifest_sha256": digest,
            "test": {"agreement/macro_f1": 1.0, "agreement/accuracy": 1.0},
        },
    )
    _trace(folder / "evaluations/test.npz")
    if name == "bf16":
        _write(folder / "evaluations/merge.json", {})


def test_guarded_children_and_additive_qat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise actual replay files and receipt checks around fake inference."""
    root, scratch = tmp_path / "experiment", tmp_path / "scratch"
    _fixture(root, scratch, monkeypatch)
    choice = finalist.freeze(root, _TRIALS, _REVISION, combined=scratch)
    _baseline(root)
    requests: list[str] = []

    def launch(module: str, *args: str | Path) -> None:
        if module == "precision":
            assert (
                args[args.index("--candidate") + 2]
                == root / "checkpoints/tuning/expanded32"
            )
            assert args[args.index("--data") + 1] == scratch / "full"
            assert args[args.index("--output") + 1] == root / _PACKED
            name = str(args[args.index("--variant") + 1])
            if "--max-steps" in args:
                assert "--test" not in args and "--trace-phases" in args
                requests.append("probe-" + name)
            else:
                assert "--test" in args
                requests.append(name)
                _export(root, name, scratch)
        else:
            assert module == "finalist"
            monkeypatch.setattr(sys, "argv", [module, *map(str, args)])
            finalist.main()

    def fake_native(*args: Any, cache: Path) -> tuple[None, None, None]:
        assert cache == scratch / "features"
        _trace(args[-1])
        _write(args[-1].with_suffix(".json"), {})
        return None, None, None

    def fake_score(*args: Any) -> None:
        _trace(args[-2] / f"{args[-1]}.npz")
        _write(args[-2] / f"{args[-1]}.json", {})

    monkeypatch.setattr(series, "invoke", launch)
    monkeypatch.setattr(training_run, "require_devices", lambda *a: None)
    monkeypatch.setattr(compare_runs, "native", fake_native)
    monkeypatch.setattr(precision, "score", fake_score)
    monkeypatch.setattr(precision, "load_export", lambda *a: (None, None, None))
    monkeypatch.setattr(
        train_data, "read", lambda *a, **kw: ({"test": []}, "cache")
    )
    monkeypatch.setattr(
        decisions, "measure", lambda *a: {"suite_sha256": "suite", "correct": 1}
    )
    monkeypatch.setattr(
        teacher_trace, "decoded", lambda *a, **kw: np.arange(8, dtype=np.int32)
    )
    monkeypatch.setattr(
        challenge,
        "measure",
        lambda *a: {"groups": {"Pooled": {"student_hits": 2}}},
    )
    monkeypatch.setenv("TURN_MAX_RSS_GIB", "35")
    for variant in ("bf16", "int4"):
        _write(root / _PACKED / variant / "summary.json", {"validation": {}})
    _write(root / _PACKED / "bf16/evaluations/merge.json", {})
    finalist.score(root, choice, scratch, qat=False)
    assert requests == ["bf16", "int4"]
    finalist.score(root, choice, scratch, qat=True)
    assert requests == ["bf16", "int4", "probe-qat-int4", "qat-int4"]
    metrics = root / _REPORT / "native/metrics.json"
    assert (
        json.loads(metrics.read_bytes())["replay"]["agreement"]["macro_f1"] == 1
    )
    metrics.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        finalist.score(root, choice, scratch, qat=True)
