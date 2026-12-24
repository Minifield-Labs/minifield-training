"""Conversation-clustered estimates for paired external evaluation traces."""

import dataclasses
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import evaluate
from examples.turn_detection import teacher_trace
from minifield_training.artifacts import files

FINALISTS = (
    "finalist-native",
    "finalist-bf16",
    "finalist-int4",
    "finalist-qat-int4",
)
FULL = re.compile(r"full-all-([A-Za-z0-9][A-Za-z0-9_-]{0,63})")
_DRAWS = 2000
_SEED = 43
_NAMES = ("take_turn", "acknowledge", "other")
_SESSION = re.compile(r"(turn|processed|v2)-([0-9a-f]{24})(--1)?")
type Counts = NDArray[np.int64]
type Bool = NDArray[np.bool_]
type Codes = NDArray[np.int32]
type Report = dict[str, Any]


def supplemental_trace(root: Path, name: str, cohort: str) -> Path:
    """Verify the frozen scoring receipt without opening any model weights."""
    match = FULL.fullmatch(name)
    if (not match and name not in FINALISTS) or cohort not in (
        "independent",
        "challenge",
    ):
        raise ValueError("Unknown finalist or cohort")
    variant = name.removeprefix("finalist-")
    base = "evaluations/tuning/finalist"
    folder = (
        f"evaluations/full-all/{match[1]}" if match else f"{base}/{variant}"
    )
    receipt = json.loads(
        files.contained_file(root, folder + "/receipt.json").read_bytes()
    )
    selection = base + "/selection.json"
    inputs = files.verify(
        root, (files.FileEntry(k, v) for k, v in receipt["inputs"].items())
    )
    required = {
        f"datasets/{source}/{part}/manifest.json"
        for source in ("independent", "challenge")
        for part in ("raw", "onsets", "teacher-labels", "full")
    }
    if match:
        run = f"checkpoints/full-all/{match[1]}"
        selected = f"{run}/selected.json"
        if selected not in inputs:
            raise ValueError("Missing full checkpoint selection")
        step = json.loads(inputs[selected].read_bytes())["selected_step"]
        required.update(
            {
                f"{run}/run.json",
                f"{run}/checkpoints/step-{step:08d}/manifest.json",
                f"{run}/evaluations/adapted-test.npz",
                f"{run}/evaluations/adapted-test.json",
                f"{run}/evaluations/native-test-receipt.json",
                "datasets/all/full/manifest.json",
            }
        )
    else:
        if selection not in inputs:
            raise ValueError("Missing finalist scoring inputs")
        winner = json.loads(inputs[selection].read_bytes())["selected"]
        if f"checkpoints/tuning/{winner}/adapter/config.json" not in inputs:
            raise ValueError("Missing selected adapter identity")
    if not required <= inputs.keys():
        raise ValueError("Missing finalist scoring inputs")
    traces = {"independent", "challenge"}
    if match or variant == "native":
        traces.add("test")
    elif (
        f"checkpoints/tuning/finalist/precision/{variant}/model/manifest.json"
        not in inputs
    ):
        raise ValueError("Missing finalist precision identity")
    expected = {f"{key}.{ext}" for key in traces for ext in ("npz", "json")}
    published = files.verify(
        root / folder,
        (files.FileEntry(k, v) for k, v in receipt["files"].items()),
        expected_paths=frozenset(expected | {"metrics.json"}),
    )
    return published[f"{cohort}.npz"]


def finalist_trace(root: Path, name: str, cohort: str) -> Path:
    """Read only a named tuning finalist."""
    if name not in FINALISTS:
        raise ValueError("Unknown finalist")
    return supplemental_trace(root, name, cohort)


@dataclasses.dataclass(frozen=True)
class Trace:
    """Validated predictions from one external test inventory."""

    teacher: Codes
    student: Codes
    labels: Codes
    playing: Bool
    groups: dict[str, dict[str, list[slice]]]
    sessions: NDArray[np.str_]
    offsets: Counts
    teacher_logits: NDArray[np.float32]


def require_same(left: Trace, right: Trace) -> None:
    """Require identical input timelines before pairing two students."""
    for key in ("sessions", "offsets", "playing", "labels", "teacher_logits"):
        if not np.array_equal(getattr(left, key), getattr(right, key)):
            raise ValueError(f"Different external timeline: {key}")


def load(path: Path) -> Trace:
    """Read aligned external predictions grouped by source and recording."""
    with np.load(path, allow_pickle=False) as data:
        sessions, offsets = np.asarray(data["sessions"]), np.asarray(
            data["offsets"]
        )
        teacher, student = np.asarray(data["teacher_logits"]), np.asarray(
            data["student_logits"]
        )
        playing, labels = np.asarray(data["playing"]), np.asarray(
            data["labels"]
        )
    if (
        sessions.ndim != 1
        or sessions.dtype.kind != "U"
        or not sessions.size
        or len(set(sessions.tolist())) != sessions.size
        or offsets.shape != (sessions.size + 1,)
        or offsets.dtype.kind != "i"
        or offsets[0] != 0
        or offsets[-1] != playing.size
        or np.any(offsets[1:] <= offsets[:-1])
        or playing.ndim != 1
        or playing.dtype != np.bool_
        or labels.dtype.kind != "i"
        or labels.shape != playing.shape
        or not np.isin(labels, (-1, 3, 4)).all()
        or np.any((labels != -1) & ~playing)
        or teacher.shape != (playing.size, 8)
        or student.shape != teacher.shape
        or not np.isfinite(teacher).all()
        or not np.isfinite(student).all()
    ):
        raise ValueError("Invalid external trace")
    groups: dict[str, dict[str, list[slice]]] = {}
    for i, session in enumerate(sessions.tolist()):
        match = _SESSION.fullmatch(session)
        if not match:
            raise ValueError("Expected external recording IDs")
        source, key, _ = match.groups()
        span = slice(int(offsets[i]), int(offsets[i + 1]))
        if source != "turn" and np.any(labels[span] != -1):
            raise ValueError("Unexpected annotations outside the turn corpus")
        groups.setdefault(source, {}).setdefault(key, []).append(span)
    ids = [key for recordings in groups.values() for key in recordings]
    if len(set(ids)) != len(ids):
        raise ValueError("Recording ID repeated across sources")
    for recordings in groups.values():
        for pair in recordings.values():
            if len(pair) != 2 or len(playing[pair[0]]) != len(playing[pair[1]]):
                raise ValueError("Expected two aligned perspectives")
    return Trace(
        teacher.argmax(-1).astype(np.int32),
        student.argmax(-1).astype(np.int32),
        labels.astype(np.int32),
        playing,
        groups,
        sessions,
        offsets,
        teacher,
    )


def _bounds(values: NDArray[np.float64]) -> list[float] | None:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return None
    return [float(v) for v in np.quantile(finite, [0.025, 0.975])]


def _agreement_intervals(counts: Counts, draws: Counts) -> Report:
    if len(counts) < 2:
        return {"accuracy": None, "macro_f1": None}
    batch = (draws @ counts.reshape(len(counts), 64)).reshape(-1, 8, 8)
    hits = np.diagonal(batch, axis1=1, axis2=2)
    support = batch.sum(2)
    f1 = 2 * hits / np.maximum(1, support + batch.sum(1))
    macro = (f1 * (support > 0)).sum(1) / (support > 0).sum(1)
    return {
        "accuracy": _bounds(hits.sum(1) / support.sum(1)),
        "macro_f1": _bounds(macro),
    }


def _event_counts(reference: Codes, teacher: Codes, student: Codes) -> Counts:
    # [reference class, teacher choice, student choice]. Keep off-task
    # choices in the denominator even when both models choose another state.
    valid = reference >= 0
    t = np.where(np.isin(teacher[valid], (3, 4)), teacher[valid] - 3, 2)
    s = np.where(np.isin(student[valid], (3, 4)), student[valid] - 3, 2)
    return np.bincount(
        9 * (reference[valid] - 3) + 3 * t + s, minlength=18
    ).reshape((2, 3, 3))


def paired(counts: Counts, draws: Counts) -> Report:
    """Resample teacher, student and joint hits by conversation."""
    totals = counts.sum(axis=0)
    n, t, s, joint = map(int, totals)
    summary: Report = {
        "steps": n,
        "conversations": int(np.count_nonzero(counts[:, 0])),
        "both_correct": joint,
        "teacher_only": t - joint,
        "student_only": s - joint,
        "neither": n - t - s + joint,
    }
    sampled = draws @ counts
    valid = sampled[:, 0] > 0
    summary["supported_draws"] = int(valid.sum())
    for name, correct, replicates in (
        ("teacher", t, sampled[:, 1]),
        ("student", s, sampled[:, 2]),
        ("student_minus_teacher", s - t, sampled[:, 2] - sampled[:, 1]),
    ):
        summary[name] = correct / n if n else None
        summary[name + "_ci95"] = (
            _bounds(replicates[valid] / sampled[valid, 0])
            if summary["conversations"] >= 2
            else None
        )
    return summary


def _annotated(counts: Counts, draws: Counts) -> Report | None:
    if not counts.any():
        return None
    result: Report = {"steps": int(counts.sum())}
    hits = []
    for i in range(2):
        x = counts[:, i]
        hits.append(
            np.stack(
                (
                    x.sum((1, 2)),
                    x[:, i, :].sum(1),
                    x[:, :, i].sum(1),
                    x[:, i, i],
                ),
                axis=1,
            )
        )
    for model, axis in (("teacher", 2), ("student", 1)):
        confusion = counts.sum(0).sum(axis)
        result[model] = {
            key: {col: int(row[j]) for j, col in enumerate(_NAMES)}
            for key, row in zip(_NAMES[:2], confusion, strict=True)
        }
    result["paired"] = paired(hits[0] + hits[1], draws)
    result["recall"] = {
        name: paired(hits[i], draws) for i, name in enumerate(_NAMES[:2])
    }
    return result


def _corpus(trace: Trace, recordings: dict[str, list[slice]]) -> Report:
    order = []
    boundaries = []
    for cluster, key in enumerate(sorted(recordings)):
        for span in recordings[key]:
            order.append(np.arange(span.start, span.stop))
            boundaries.append(cluster)
    indices = np.concatenate(order)
    sizes = np.asarray([len(x) for x in order])
    starts = np.zeros(indices.size, np.bool_)
    starts[np.cumsum(sizes) - sizes] = True
    labels = trace.labels[indices]
    playing = trace.playing[indices]
    teacher, student = trace.teacher[indices], trace.student[indices]
    n = len(recordings)
    draws = np.random.default_rng(_SEED).multinomial(
        n, np.full(n, 1 / n), size=_DRAWS
    )
    groups = np.repeat(np.asarray(boundaries), sizes)
    counts = np.bincount(
        64 * groups + 8 * teacher + student, minlength=64 * n
    ).reshape((n, 8, 8))
    offsets = np.cumsum([0, *sizes.reshape(n, 2).sum(1)])
    events = np.stack(
        [
            _event_counts(labels[a:b], teacher[a:b], student[a:b])
            for a, b in zip(offsets[:-1], offsets[1:], strict=True)
        ]
    )
    return {
        "conversations": n,
        "perspectives": 2 * n,
        "steps": len(indices),
        "playback_steps": int(playing.sum()),
        "agreement": evaluate.compare(teacher, student, playing, starts),
        "agreement_ci95": _agreement_intervals(counts, draws),
        "annotated": _annotated(events, draws),
    }


def measure(path: Path, *, decoded: Path | None = None) -> Report:
    """Compare both models on matched test steps and resample whole pairs."""
    trace = load(path)
    if decoded is not None:
        trace = dataclasses.replace(
            trace,
            teacher=teacher_trace.decoded(path, decoded, evaluation_only=True),
        )
    return {
        "bootstrap": {
            "unit": "conversation",
            "draws": _DRAWS,
            "seed": _SEED,
            "level": 0.95,
        },
        "corpora": {
            name: _corpus(trace, rows)
            for name, rows in sorted(trace.groups.items())
        },
    }
