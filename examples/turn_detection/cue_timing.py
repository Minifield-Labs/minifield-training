"""Explore first event delays on immutable annotated playback traces."""

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import cue_inventory
from examples.turn_detection import independent
from examples.turn_detection import teacher_trace
from minifield_training.artifacts import files
from minifield_training.core import json_io

_VARIANTS = (*"ABCDE", "bf16", "fp8", "int8", "int4", "qat-int4")
_CHOICES = (*_VARIANTS, *independent.FINALISTS)
_COHORTS = ("independent", "challenge")
_LAGS = np.arange(5)
_PRIMARY = 3
_DRAWS = 2000
_SEED = 43
type Record = dict[str, Any]
type Array = NDArray[Any]
type Results = tuple[Array, Array]


def _first(events: Array, indices: Array, valid: Array) -> Array:
    """Carry the earliest call forward even when a later one is correct."""
    choices = np.where(valid, events[indices], 0)
    for lag in range(1, 5):
        prev = choices[:, lag - 1]
        choices[:, lag] = np.where(prev, prev, choices[:, lag])
    return choices


def _events(states: Array, playing: Array) -> Array:
    active = np.where(playing & np.isin(states, (3, 4)), states, 0)
    return np.where(active != np.r_[0, active[:-1]], active, 0)


def match(
    states: Array, labels: Array, playing: Array
) -> tuple[Array, Array, Array, Array]:
    """Match calls and chance hits within a single playback timeline."""
    cues = np.flatnonzero(labels >= 0)
    if not cues.size or not playing[cues].all():
        raise ValueError("Expected playback cues")
    indices = cues[:, None] + _LAGS
    ends = np.append(cues[1:], len(states))
    valid = indices < ends[:, None]
    inside = indices < len(states)
    indices = np.minimum(indices, len(states) - 1)
    valid &= np.logical_and.accumulate(playing[indices], axis=1)
    events = _events(states, playing)
    calls = _first(events, indices, valid)

    # Average every cyclic offset of the onset train among playing steps.
    # The first k consecutive positions after a cue are always contiguous
    # in this compressed array. Only actual eligible window lengths matter.
    pool = events[playing]
    rotations = (np.arange(pool.size)[:, None] + _LAGS) % pool.size
    shifted = _first(pool, rotations, np.ones_like(rotations, dtype=bool))
    rates = np.stack([(shifted == code).mean(axis=0) for code in (3, 4)])
    widths = np.minimum(valid.sum(1)[:, None] - 1, _LAGS)
    chance = rates[labels[cues, None] - 3, widths]
    return (
        calls,
        chance,
        np.where(inside, states[indices], -1),
        ~valid[:, _PRIMARY],
    )


@dataclasses.dataclass(frozen=True)
class _Clusters:
    """One shared resampling plan for all paired comparisons."""

    ids: Array
    draws: Array

    def paired(
        self, idx: Array, hits: Array, chance: Array, teacher: Results
    ) -> Record:
        """Summarize paired hits and uncertainty at the fixed deadline."""
        other = teacher[0][idx]
        delta = hits[:, _PRIMARY].astype(np.int64) - other[:, _PRIMARY]
        adjusted = delta - chance[:, _PRIMARY] + teacher[1][idx]
        n = self.draws.shape[1]
        totals = np.bincount(self.ids[idx], minlength=n)
        mass = self.draws @ totals
        valid = mass > 0
        count = int(np.count_nonzero(totals))

        def interval(values: Array) -> list[float] | None:
            if count <= 2 or valid.sum() < 2:
                return None
            net = np.bincount(self.ids[idx], weights=values, minlength=n)
            diff = np.einsum("ij,j->i", self.draws, net)[valid] / mass[valid]
            return [float(x) for x in np.quantile(diff, (0.025, 0.975))]

        return {
            "student_only": (hits & ~other).sum(0).tolist(),
            "teacher_only": (other & ~hits).sum(0).tolist(),
            "conversations": count,
            "supported_draws": int(valid.sum()),
            "delta_at_3": float(delta.mean()) if delta.size else None,
            "ci95_at_3": interval(delta),
            "adjusted_delta_at_3": float(adjusted.mean())
            if delta.size
            else None,
            "adjusted_ci95_at_3": interval(adjusted),
        }


def _clusters(data: Path, trace: independent.Trace) -> _Clusters:
    rows = json.loads(
        files.contained_file(data, "raw/manifest.json").read_bytes()
    )["sessions"]
    names = trace.sessions
    bases = [name.removesuffix("--1") for name in names]
    keys = sorted(key for key in rows if key.startswith("turn-"))
    if not keys or set(names) != {
        key + suffix for key in rows for suffix in ("", "--1")
    }:
        raise ValueError("Expected paired recordings")
    strata = np.asarray(
        [
            rows[key]["stratum"] if data.name == "challenge" else "all"
            for key in keys
        ]
    )
    draws = np.zeros((_DRAWS, len(keys)), np.int64)
    rng = np.random.default_rng(_SEED)
    for group in sorted(set(strata)):
        selected = strata == group
        n = int(selected.sum())
        draws[:, selected] = rng.multinomial(n, np.full(n, 1 / n), size=_DRAWS)
    mapping = {key: i for i, key in enumerate(keys)}
    ids = np.repeat(
        [mapping.get(key, -1) for key in bases], np.diff(trace.offsets)
    )
    return _Clusters(ids[trace.labels >= 0], draws)


def _summary(
    target: Array,
    calls: Array,
    chance: Array,
    frames: Array,
    truncated: Array,
    teachers: dict[str, Results],
    clusters: _Clusters,
    idx: Array,
) -> Record:
    hits = calls == target[:, None]
    return {
        "cues": len(target),
        "exact_frame_correct": int((target == frames[:, 0]).sum()),
        "already_active": int(
            (np.isin(frames[:, 0], (3, 4)) & (calls[:, 0] == 0)).sum()
        ),
        "already_correct": int(((target == frames[:, 0]) & ~hits[:, 0]).sum()),
        "truncated_at_3": int(truncated.sum()),
        "correct": hits.sum(0).tolist(),
        "wrong_stop": ((calls == 3) & (target[:, None] == 4)).sum(0).tolist(),
        "wrong_ack": ((calls == 4) & (target[:, None] == 3)).sum(0).tolist(),
        "missing": (calls == 0).sum(0).tolist(),
        "chance_correct": chance.sum(0).round(4).tolist(),
        "frame_states": [
            np.bincount(col[col >= 0], minlength=8).tolist() for col in frames.T
        ],
        "paired": {
            name: clusters.paired(idx, hits, chance, other)
            for name, other in teachers.items()
        },
    }


def _subtypes(data: Path, trace: independent.Trace) -> Array:
    sidecar = files.contained_file(data, "onsets/labels.json")
    index = json.loads(
        files.contained_file(data, "onsets/manifest.json").read_bytes()
    )
    if index["labels_sha256"] != json_io.digest_file(sidecar) or index[
        "raw_sha256"
    ] != json_io.digest_file(files.contained_file(data, "raw/manifest.json")):
        raise ValueError("Stale onset labels")
    rows = json.loads(sidecar.read_bytes())
    if set(rows) != set(trace.sessions):
        raise ValueError("Different session inventories")
    labels = trace.labels
    kinds = np.full(len(labels), "", dtype="U64")
    for i, name in enumerate(trace.sessions):
        start, end = trace.offsets[i : i + 2]
        for event in rows[name]["events"]:
            step = event["step"]
            if step is None:
                continue
            kind = event["kind"]
            if (
                not name.startswith("turn-")
                or not 0 <= step < end - start
                or kinds[start + step]
                or labels[start + step] != cue_inventory.TARGETS[kind]
            ):
                raise ValueError("Cue subtype or timing mismatch")
            kinds[start + step] = kind
    if not np.any(labels >= 0) or not np.array_equal(kinds != "", labels >= 0):
        raise ValueError("Missing annotation coverage")
    return np.asarray(kinds[labels >= 0])


def _score(
    trace: independent.Trace,
    kinds: Array,
    states: Array,
    teachers: dict[str, Results],
    clusters: _Clusters,
) -> tuple[Record, Results]:
    labels = trace.labels
    spans = [
        slice(a, b)
        for name, a, b in zip(
            trace.sessions, trace.offsets[:-1], trace.offsets[1:], strict=True
        )
        if name.startswith("turn-")
    ]
    parts = [
        match(states[s], labels[s], trace.playing[s])
        for s in spans
        if np.any(labels[s] >= 0)
    ]
    calls, chance, frames, truncated = [
        np.concatenate(items) for items in zip(*parts, strict=True)
    ]
    target = labels[labels >= 0]
    groups = {
        "all": target >= 0,
        "interrupt": target == 3,
        "ack": target == 4,
        **{name: kinds == name for name in cue_inventory.TARGETS},
    }
    scores = {
        group: _summary(
            target[idx],
            calls[idx],
            chance[idx],
            frames[idx],
            truncated[idx],
            teachers,
            clusters,
            idx,
        )
        for group, idx in groups.items()
    }
    playing = trace.playing
    hours = sum(int(playing[s].sum()) for s in spans) * 0.320 / 3600
    events = np.concatenate([_events(states[s], playing[s]) for s in spans])
    scores["all"]["playback_hours"] = hours
    scores["all"]["onsets_per_hour"] = {
        key: int((events == code).sum()) / hours
        for key, code in (("take_turn", 3), ("acknowledge", 4))
    }
    return scores, (calls == target[:, None], chance[:, _PRIMARY])


def _verified_trace(root: Path, cohort: str, name: str) -> tuple[Path, str]:
    if name in independent.FINALISTS or independent.FULL.fullmatch(name):
        path = independent.supplemental_trace(root, name, cohort)
        return path, json_io.digest_file(path)
    folder, filename, key = (
        ("comparison", "external.npz", "external")
        if cohort == "independent"
        else ("challenge", "test.npz", "test.npz")
    )
    source = root / "evaluations" / folder / name
    path = files.contained_file(source, filename)
    digest = json_io.digest_file(path)
    metrics = json.loads(
        files.contained_file(source, "metrics.json").read_bytes()
    )
    if digest != metrics["sha256"][key]:
        raise ValueError("Trace digest changed")
    return path, digest


def measure(root: Path, cohort: str, variants: list[str]) -> Record:
    """Compute one common teacher and independently paired student results."""
    if (
        cohort not in _COHORTS
        or not variants
        or any(
            v not in _CHOICES and not independent.FULL.fullmatch(v)
            for v in variants
        )
    ):
        raise ValueError("Invalid cohort or variants")
    data = root / "datasets" / cohort
    result: Record = {
        "exploratory": True,
        "primary_lag": _PRIMARY,
        "seed": _SEED,
        "draws": _DRAWS,
        "cohort": cohort,
        "trace_sha256": {},
        "scores": {},
    }
    teachers: dict[str, Results] = {}
    reference = None
    for name in variants:
        path, digest = _verified_trace(root, cohort, name)
        result["trace_sha256"][name] = digest
        trace = independent.load(path)
        if reference is None:
            reference = trace
            kinds = _subtypes(data, trace)
            decoded = teacher_trace.decoded(
                path, data / "teacher-labels", evaluation_only=True
            )
            clusters = _clusters(data, trace)
            for label, states in (
                ("raw", trace.teacher),
                ("decoded", decoded),
            ):
                result["scores"][label], teachers[label] = _score(
                    trace, kinds, states, {}, clusters
                )
        else:
            independent.require_same(reference, trace)
        result["scores"][name], _ = _score(
            trace, kinds, trace.student, teachers, clusters
        )
    return result


def main() -> None:
    """Publish diagnostic counts separately from registered exact scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cohort", choices=_COHORTS)
    parser.add_argument("--variant", action="append")
    args = parser.parse_args()
    variants = sorted(set(args.variant)) if args.variant else list(_VARIANTS)
    for cohort in ([args.cohort] if args.cohort else _COHORTS):
        result = measure(args.root, cohort, variants)
        dest = args.root / "evaluations/cue-timing" / cohort
        dest.mkdir(exist_ok=True, parents=True)
        stem = "-".join(variants) if args.variant else "all"
        files.write_json(dest / f"{stem}.json", result)
        for name, groups in result["scores"].items():
            print(
                cohort,
                name,
                "exact",
                groups["all"]["exact_frame_correct"],
                "interrupt",
                groups["interrupt"]["correct"],
                "ack",
                groups["ack"]["correct"],
                "chance",
                groups["all"]["chance_correct"],
                "wrong_stop",
                groups["ack"]["wrong_stop"],
                flush=True,
            )
            for other, row in groups["all"]["paired"].items():
                bounds = row["ci95_at_3"]
                print(
                    cohort,
                    name,
                    "+3 vs",
                    other,
                    "student/teacher only",
                    row["student_only"][_PRIMARY],
                    row["teacher_only"][_PRIMARY],
                    "delta",
                    round(row["delta_at_3"], 4),
                    "CI",
                    [round(v, 4) for v in bounds] if bounds else None,
                    "adjusted",
                    round(row["adjusted_delta_at_3"], 4),
                    "CI",
                    row["adjusted_ci95_at_3"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
