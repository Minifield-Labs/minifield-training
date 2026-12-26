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
from examples.turn_detection import extra_corpora
from examples.turn_detection import independent
from examples.turn_detection import precision
from examples.turn_detection import replay
from examples.turn_detection import report
from examples.turn_detection import research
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


def _ids() -> dict[str, str]:
    return {
        source: source + "-" + hashlib.sha256(source.encode()).hexdigest()[:24]
        for source in extra_corpora.SOURCES
    }


def _trace(path: Path, external: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = _ids().values()
    names = (
        [key + part for key in ids for part in ("", "--1")]
        if external
        else ["held-out"]
    )
    count = len(names)
    teacher = np.tile(np.eye(8, dtype=np.float32), (count, 1))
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
    decoded = root / "datasets/independent/teacher-labels"
    data = {
        "variant": name,
        "independent_decoded": independent.measure(external, decoded=decoded),
        "decoded_manifest_sha256": json_io.digest_file(
            decoded / "manifest.json"
        ),
        "decoded_trace_sha256": json_io.digest_file(external),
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
            "suite_sha256": decisions.suite_digest(),
            "expected": expected,
            "predicted": predicted,
            "count": 48,
            "correct": 47,
        },
    }
    _save(folder / "metrics.json", data)


def _teacher(folder: Path, stems: list[str], *, external: bool) -> None:
    files_ = ["test/" + stem + ".npz" for stem in stems]
    if not external:
        files_.extend(["train/a.npz", "validation/b.npz"])
    digests = {}
    for key in files_:
        path = folder / key
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            logits=np.eye(8, dtype=np.float32),
            decoded=np.zeros(8, dtype=np.int32),
        )
        digests[key] = json_io.digest_file(path)
    _save(folder / "manifest.json", digests)


def _sample(root: Path) -> None:
    extra = root / "datasets/independent"
    original = root / "datasets/raw/manifest.json"
    _save(original, {"sessions": {"prior": {"speakers": ["old", "other"]}}})
    probe = extra / "probe.json"
    revision = "f" * 40
    _save(
        probe,
        {
            "turn": {
                "repo": extra_corpora.SOURCES["turn"],
                "revision": revision,
                "items": ["turn"],
            }
        },
    )
    sessions = {
        key: {
            "source": source,
            "item": source,
            "steps": 8,
            "split": "test",
            "playing_steps": {key: 8, key + "--1": 8},
            "session_hash": hashlib.sha256(source.encode()).hexdigest(),
            "speakers": [
                hashlib.sha256(x.encode()).hexdigest() for x in ("old", source)
            ],
            "prior_speaker_count": 1,
        }
        for source, key in _ids().items()
    }
    raw = extra / "raw/manifest.json"
    _save(
        raw,
        {
            "sessions": sessions,
            "evaluation_only": True,
            "split_counts": {"test": 3},
            "reverse": True,
            "probe_sha256": json_io.digest_file(probe),
            "revisions": {"turn": revision},
            "source_counts": {"turn": 1, "processed": 1, "v2": 1},
            "excluded_sha256": json_io.digest_file(original),
        },
    )
    labels = extra / "onsets/labels.json"
    stems = [key + part for key in sessions for part in ("", "--1")]
    events = [
        {
            "start": 960,
            "step": 3,
            "kind": "Floor-taking Competitive Interruption",
        },
        {"start": 1280, "step": 4, "kind": "Acknowledgement Backchannel"},
    ]
    _save(
        labels, {k: {"events": events if k == stems[0] else []} for k in stems}
    )
    _save(
        extra / "onsets/manifest.json",
        {
            "format": "minifield.turn-onsets/1",
            "raw_sha256": json_io.digest_file(raw),
            "probe_sha256": json_io.digest_file(probe),
            "revision": revision,
            "labels_sha256": json_io.digest_file(labels),
            "raw_files": dict.fromkeys(stems, "a" * 64),
        },
    )
    _teacher(extra / "teacher-labels", stems, external=True)
    _teacher(root / "teacher-labels", ["held-out"], external=False)


@pytest.fixture(name="experiment")
def fixture_experiment(tmp_path: Path) -> Path:
    """Build a matched example without fetching weights or recordings."""
    _sample(tmp_path)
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


def test_both_references(experiment: Path) -> None:
    """Early A/B replay and final reports preserve identical detailed scores."""
    research.first_results(experiment, decoded=True)
    report.publish(experiment)
    directory = experiment / "evaluations"
    saved = json.loads((directory / "comparison/held-out.json").read_bytes())
    assert saved["teacher_manifest_sha256"] == json_io.digest_file(
        experiment / "teacher-labels/manifest.json"
    )
    assert set(saved["runs"]) == {*"ABCDE", *precision.VARIANTS}
    for name, item in saved["runs"].items():
        assert item["trace_sha256"] == json_io.digest_file(
            experiment / item["trace"]
        )
        for ref, suffix in (("argmax", ""), ("decoded", "-decoded")):
            if name in ("A", "B"):
                path = directory / "replay" / f"{name}{suffix}.json"
                assert json.loads(path.read_bytes()) == item[ref]
            assert "premature_end_steps" in item[ref]["agreement"]
            assert "respond/missed" in item[ref]["actions"]
            assert "respond/one_step_early" in item[ref]["actions"]
            assert "early_responses/resumed" in item[ref]["actions"]
            for state in (
                "silent",
                "speaking",
                "third_party",
                "take_turn",
                "acknowledge",
                "eager_end",
                "resumed",
                "confirmed_end",
            ):
                for measure in ("precision", "recall", "support", "f1"):
                    assert f"{state}/{measure}" in item[ref]["agreement"]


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
    assert "| Teacher-argmax | 1.0000 | n/a" in text
    assert "| Teacher-decoded | 0.0000 | n/a" in text
    assert "Interruption recall vs Teacher-decoded" in text
    assert "Acknowledgement recall vs Teacher-argmax" in text
    assert "Held-out vs Teacher-decoded" in text
    assert "processed agreement" in text
    assert "80.00%" in text
    assert "| turn | 1 | 2 | 1 | 0 | 0 |" in text


@pytest.mark.parametrize(
    ("failure", "reason"),
    (
        ("partial", r"qat-int4/metrics\.json"),
        ("routes", "Mismatched decision suite"),
        ("labels", "External scores or sources differ for qat-int4"),
        ("trace", "Comparison trace changed: .*qat-int4/external"),
        ("cache", "Comparison timelines or external caches differ"),
        ("selection", "Invalid precision selection"),
        ("decoded", "Decoded comparison differs for qat-int4"),
        ("decoded_sha", "Decoded evaluation inputs changed"),
    ),
)
def test_reject_incomplete(experiment: Path, failure: str, reason: str) -> None:
    """Fail before publishing when one observation is missing or mispaired."""
    folder = experiment / "evaluations/comparison"
    path = folder / "qat-int4/metrics.json"
    data = json.loads(path.read_bytes())
    if failure == "partial":
        path.unlink()
    elif failure == "selection":
        selection = experiment / "checkpoints/precision/selection.json"
        choices = json.loads(selection.read_bytes())
        choices["selected"] = choices["candidates"][1]
        _save(selection, choices)
    elif failure == "trace":
        _trace(path.parent / "external.npz", False)
    else:
        if failure == "routes":
            data["decisions"]["expected"].reverse()
        elif failure == "decoded":
            data["independent_decoded"] = data["independent"]
        elif failure == "decoded_sha":
            data["decoded_manifest_sha256"] = "c" * 64
        elif failure == "cache":
            data["external_cache_sha256"] = "b" * 64
        else:
            data["independent"]["corpora"]["turn"]["annotated"]["steps"] = 4
        _save(path, data)
    error = FileNotFoundError if failure == "partial" else ValueError
    with pytest.raises(error, match=reason):
        report.publish(experiment)
    assert not (folder / "held-out.json").exists()
    assert not (folder / "summary.json").exists()
    assert not (folder / "report.md").exists()


def test_old_labels_across_every_run(experiment: Path) -> None:
    """Require sidecar alignment even if every run used the same old labels."""
    sidecar = experiment / "datasets/independent/onsets"
    path = sidecar / "labels.json"
    labels = json.loads(path.read_bytes())
    labels[_ids()["turn"]]["events"][1]["step"] = 5
    _save(path, labels)
    manifest = sidecar / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data["labels_sha256"] = json_io.digest_file(path)
    _save(manifest, data)
    with pytest.raises(ValueError, match="revised onsets"):
        report.publish(experiment)
