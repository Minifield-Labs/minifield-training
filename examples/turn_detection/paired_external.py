"""Secondary paired analysis of frozen external traces on CPU."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import compare_runs
from examples.turn_detection import independent
from examples.turn_detection import replay
from examples.turn_detection import teacher_trace
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.evaluation import bootstrap

_EVENTS = ("stop", "respond")
_RATES = ("early_responses", "unmatched_stops", "stopped_on_ack")
type Report = dict[str, Any]
type Counts = independent.Counts
type Values = NDArray[np.float64]


def verified_path(root: Path, name: str) -> Path:
    """Resolve the independent trace after verifying its scoring inputs."""
    if name.startswith(("finalist-", "full-all-")):
        return independent.supplemental_trace(root, name, "independent")
    _, descriptor, _ = compare_runs.inputs(root, name)
    folder = f"evaluations/comparison/{name}"
    result = files.read_json(root, folder + "/metrics.json")
    if (
        result["paths"]["external"] != folder + "/external.npz"
        or result.get("independent_decoded") is None
    ):
        raise ValueError("Incomplete external comparison")
    compare_runs.verify(
        root, result, compare_runs.source_identity(root, name, descriptor)
    )
    return root / folder / "external.npz"


def _counts(
    trace: independent.Trace, target: independent.Codes, spans: list[slice]
) -> Counts:
    ix = np.concatenate([np.arange(s.start, s.stop) for s in spans])
    starts = np.zeros(len(ix), bool)
    starts[[0, len(ix) // 2]] = True
    ref, pred = target[ix], trace.student[ix]
    actions = replay.compare(ref, pred, trace.playing[ix], starts)
    matrix = np.bincount(8 * ref + pred, minlength=64).reshape(8, 8)
    rows = np.stack((matrix.sum(1), matrix.sum(0), matrix.diagonal()), 1)
    extra = []
    for event in _EVENTS:
        hits = actions[event + "/matched"]
        actual = hits + actions[event + "/missed"]
        chosen = hits + actions[event + "/extra"]
        shifted = (
            actions[event + "/one_step_early"]
            + actions[event + "/one_step_late"]
        )
        extra.extend([(actual, chosen, hits), (actual, chosen, hits + shifted)])
    actions["unmatched_stops"] = (
        actions["stop/extra"]
        - actions["stop/one_step_early"]
        - actions["stop/one_step_late"]
    )
    extra.extend((len(ix), 0, actions[key]) for key in _RATES)
    return np.vstack((rows, np.asarray(extra, dtype=np.int64)))


def _scores(counts: Counts) -> tuple[Counts, Values]:
    actual, chosen, hits = counts.transpose(2, 0, 1)
    values = 2.0 * hits / np.maximum(1, actual + chosen)
    values[:, -len(_RATES) :] = (
        11250.0 * hits[:, -len(_RATES) :] / actual[:, -len(_RATES) :]
    )
    values[actual == 0] = np.nan
    macro = np.nanmean(values[:, :8], axis=1)
    return (
        np.column_stack((actual[:, :8].sum(1), actual)),
        np.column_stack((macro, values)),
    )


def _summarize(before: Counts, after: Counts, draws: Counts) -> Report:
    support, left = _scores(before.sum(0, keepdims=True))
    _, right = _scores(after.sum(0, keepdims=True))
    by_recording = _scores(after)[1] - _scores(before)[1]

    def resample(counts: Counts) -> Values:
        return _scores(np.einsum("ij,jkl->ikl", draws, counts))[1]

    by_draw = resample(after) - resample(before)
    names = ["macro_f1", *train_model.STATES]
    for key in _EVENTS:
        names.extend([key + "_exact", key + "_within_one"])
    names.extend(k + "_per_hour" for k in _RATES)
    result: Report = {}
    for i, name in enumerate(names):
        individual = by_recording[:, i]
        if name.endswith("_per_hour"):
            individual = -individual
        sampled = by_draw[:, i]
        valid = sampled[np.isfinite(sampled)]
        contributors = int(np.isfinite(individual).sum())
        result[name] = {
            "support": int(support[0, i]),
            "recordings": contributors,
            "wins": int((individual > 0).sum()),
            "ties": int((individual == 0).sum()),
            "losses": int((individual < 0).sum()),
            "before": float(left[0, i]) if contributors else None,
            "after": float(right[0, i]) if contributors else None,
            "delta": float(right[0, i] - left[0, i]) if contributors else None,
            "supported_draws": len(valid),
            "ci95": (
                np.quantile(valid, [0.025, 0.975]).tolist()
                if contributors >= 3 and len(valid) >= 2
                else None
            ),
        }
    return result


def compare(root: Path, before: str, after: str) -> Report:
    """Compare the same two student streams against each reference."""
    paths = [verified_path(root, name) for name in (before, after)]
    left, right = map(independent.load, paths)
    independent.require_same(left, right)
    targets = root / "datasets/independent/teacher-labels"
    decoded = teacher_trace.decoded(
        left.timeline, targets, evaluation_only=True
    )
    sizes = {k: len(rows) for k, rows in left.groups.items()}
    if sizes != {"processed": 12, "turn": 12, "v2": 12}:
        raise ValueError("Expected 12 recordings per external corpus")
    pairs = []
    strata = []
    for source, rows in sorted(left.groups.items()):
        for key in sorted(rows):
            pairs.append(rows[key])
            strata.append(source)
    draws = bootstrap.cluster_draws(
        strata, draws=independent.DRAWS, seed=independent.SEED
    )
    result: Report = {
        "before": before,
        "after": after,
        "sources": sizes,
        "draws": independent.DRAWS,
        "seed": independent.SEED,
        "sha256": {
            p.relative_to(root).as_posix(): json_io.digest_file(p)
            for p in [*paths, targets / "manifest.json"]
        },
    }
    for kind, target in (("argmax", left.teacher), ("decoded", decoded)):
        counts = [
            np.stack([_counts(trace, target, spans) for spans in pairs])
            for trace in (left, right)
        ]
        result[kind] = _summarize(counts[0], counts[1], draws)
    return result


def main() -> None:
    """Print paired aggregate estimates and optionally save each comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pair", nargs=2, required=True, action="append")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    for before, after in args.pair:
        result = compare(args.root, before, after)
        if args.save:
            folder = args.root / "evaluations/paired-external"
            folder.mkdir(parents=True, exist_ok=True)
            files.write_json(folder / f"{before}-to-{after}.json", result)
        for key in ("argmax", "decoded"):
            print(before, "to", after, key, "support delta CI95 W/T/L")
            for name, row in result[key].items():
                if not row["support"]:
                    print(name, "unsupported")
                    continue
                bounds = row["ci95"]
                interval = (
                    f"[{bounds[0]:+.4f},{bounds[1]:+.4f}]" if bounds else "-"
                )
                print(
                    name,
                    row["support"],
                    format(row["delta"], "+.4f"),
                    interval,
                    "{wins}/{ties}/{losses}".format_map(row),
                )


if __name__ == "__main__":
    main()
