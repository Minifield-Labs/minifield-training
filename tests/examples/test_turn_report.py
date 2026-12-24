"""Synthetic ten-model report with actual replay and independent metrics."""

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from examples.turn_detection import compare_runs
from examples.turn_detection import decisions
from examples.turn_detection import independent
from examples.turn_detection import precision
from examples.turn_detection import replay
from examples.turn_detection import report
from examples.turn_detection import series
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.models.d1_omni import pretrained


def _save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    files.write_json(path, data)


def _training(run: Path, name: str) -> dict[str, Any]:
    mode = {"D": "upper", "E": "full"}.get(name, "lora")
    recipe = {
        "source": dataclasses.asdict(pretrained.BASE),
        "settings": {"rank": 64 if name == "C" else 32, "epochs": 1},
    }
    _save(run / "run.json", recipe)
    events = [{"epoch_size": 11, "trainable": 1234}, {"selected_step": 11}]
    (run / "events.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in events), encoding="utf-8"
    )
    if name == "E":
        _save(
            run / "selected.json",
            {
                "identity": json_io.digest_file(run / "run.json"),
                "selected_step": 11,
            },
        )
        descriptor = run / "checkpoints/step-00000011/manifest.json"
    else:
        descriptor = run / "adapter/config.json"
    _save(descriptor, {"step": 11, "name": name})
    metrics = {"agreement/macro_f1": 0.88, "agreement/accuracy": 0.9}
    _save(run / "evaluations/base-validation.json", metrics)
    _save(run / "evaluations/validation-00000011.json", metrics)
    return {
        "checkpoint_sha256": json_io.digest_file(descriptor),
        "mode": mode,
        "step": 11,
        "agreement/macro_f1": 0.88,
    }


def _trace(path: Path, external: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = [
        f"{source}-{i:024d}"
        for i, source in enumerate(("turn", "processed", "v2"))
    ]
    names = (
        [key + part for key in ids for part in ("", "--1")]
        if external
        else ["held-out"]
    )
    count = len(names)
    teacher = np.tile(np.eye(8), (count, 1))
    labels = np.full(count * 8, -1, np.int32)
    if external:
        labels[3:5] = [3, 4]
    np.savez(
        path,
        sessions=names,
        offsets=np.arange(count + 1) * 8,
        labels=labels,
        teacher_logits=teacher,
        student_logits=teacher,
        playing=np.ones(len(labels), bool),
    )


def _observation(root: Path, name: str) -> None:
    folder = root / "evaluations/comparison" / name
    _, descriptor, test = compare_runs.inputs(root, name)
    external = folder / "external.npz"
    _trace(external, True)
    _trace(test, False)
    traces = {"test": test, "external": external}
    expected = [r for r, _ in decisions.prompts()]
    predicted = expected.copy()
    if name == "A":
        predicted[0] = "weather"
    else:
        predicted[1] = "history"
    data = {
        "variant": name,
        "source": {
            "variant": name,
            "model": "models/d1-omni",
            "descriptor": descriptor.relative_to(root).as_posix(),
            "sha256": json_io.digest_file(descriptor),
        },
        "paths": {k: v.relative_to(root).as_posix() for k, v in traces.items()},
        "sha256": {k: json_io.digest_file(v) for k, v in traces.items()},
        "external_cache_sha256": "a" * 64,
        "independent": independent.measure(external),
        "replay": replay.trace(test),
        "decisions": {
            "task": "six-route-transcript-v1",
            "expected": expected,
            "predicted": predicted,
            "count": 48,
            "correct": 47,
        },
    }
    _save(folder / "metrics.json", data)


@pytest.fixture(name="experiment")
def fixture_experiment(tmp_path: Path) -> Path:
    """Build a matched example without fetching weights or recordings."""
    original = tmp_path / "datasets/raw/manifest.json"
    _save(original, {"sessions": {"prior": {"speakers": ["old", "other"]}}})
    sessions = {
        f"{source}-{i:024d}": {
            "source": source,
            "speakers": [
                hashlib.sha256(x.encode()).hexdigest() for x in ("old", source)
            ],
            "prior_speaker_count": 1,
        }
        for i, source in enumerate(("turn", "processed", "v2"))
    }
    _save(
        tmp_path / "datasets/independent/raw/manifest.json",
        {
            "sessions": sessions,
            "evaluation_only": True,
            "source_counts": {"turn": 1, "processed": 1, "v2": 1},
            "excluded_sha256": json_io.digest_file(original),
        },
    )
    folder = tmp_path / "checkpoints/precision"
    candidates = [
        _training(path, name) for name, path in series.paths(tmp_path).items()
    ]
    _save(
        folder / "selection.json",
        {"candidates": candidates, "selected": candidates[0]},
    )
    _training(folder / "qat-int4/training", "qat-int4")
    control = {
        "steps": 8,
        "class_changes": 0,
        "mean_kl_nats": 0.0,
        "max_logit_abs": 0.0,
        "macro_f1_before": 0.88,
        "macro_f1_after": 0.88,
    }
    _save(
        folder / "bf16/evaluations/merge.json",
        {
            k: control
            for k in ("native_to_export", "native_to_replay", "merge_only")
        },
    )
    for variant in precision.VARIANTS:
        n = 0 if variant == "bf16" else 80
        coverage = {"quantized_parameters": n, "bf16_parameters": 100 - n}
        manifest = folder / variant / "model/manifest.json"
        _save(
            manifest,
            {
                "coverage": coverage,
                "metadata": {
                    "selection_sha256": json_io.digest_file(
                        folder / "selection.json"
                    ),
                    "variant": variant,
                },
            },
        )
        _save(
            folder / variant / "summary.json",
            {
                "variant": variant,
                "compute_weights": "bfloat16",
                "reconstructed_bytes": 200,
                "model_bytes": 250 - n,
                "coverage": coverage,
                "manifest_sha256": json_io.digest_file(manifest),
                "agreement/macro_f1": 0.9,
                "agreement/accuracy": 0.93,
                "test": {"agreement/macro_f1": 1.0, "agreement/accuracy": 1.0},
            },
        )
    for name in ("A", "B", "C", "D", "E", *precision.VARIANTS):
        _observation(tmp_path, name)
    return tmp_path


def test_complete_report(experiment: Path) -> None:
    """Check paired losses, storage, supported labels and display bounds."""
    blocks = report.publish(experiment)
    folder = experiment / "evaluations/comparison"
    assert blocks == json.loads((folder / "summary.json").read_bytes())
    assert all(0 < len(x) <= 450 for x in blocks)
    text = (folder / "report.md").read_text(encoding="utf-8")
    assert "Run B supplied" in text
    assert "| A | 48 | 47 | 0 | 0 |" in text
    assert "| D | 48 | 47 | 1 | 1 |" in text
    assert "qat-int4 | int4 | +0.0000" in text
    assert "| Teacher | 1.0000 | n/a" in text
    assert "processed agreement" in text
    assert "80.00%" in text
    assert "| turn | 1 | 2 | 1 | 0 | 0 |" in text


@pytest.mark.parametrize(
    "failure", ("partial", "routes", "labels", "trace", "cache", "selection")
)
def test_reject_incomplete(experiment: Path, failure: str) -> None:
    """Fail before publishing when one observation is missing or mispaired."""
    folder = experiment / "evaluations/comparison"
    path = folder / "qat-int4/metrics.json"
    data = json.loads(path.read_bytes())
    if failure == "partial":
        path.unlink()
    elif failure == "selection":
        selection = experiment / "checkpoints/precision/selection.json"
        _save(selection, {"candidates": [], "selected": {}})
    elif failure == "trace":
        (path.parent / "external.npz").write_bytes(b"broken")
    else:
        if failure == "routes":
            data["decisions"]["expected"].reverse()
        elif failure == "cache":
            data["external_cache_sha256"] = "b" * 64
        else:
            data["independent"]["corpora"]["turn"]["annotated"]["steps"] = 4
        _save(path, data)
    with pytest.raises((ValueError, FileNotFoundError)):
        report.publish(experiment)
    assert not (folder / "summary.json").exists()
    assert not (folder / "report.md").exists()
