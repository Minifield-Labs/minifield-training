"""Verify a restored policy and compare grounding by whole screenshots."""

import argparse
from pathlib import Path

import numpy as np

from examples.skycua import records
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.evaluation import bootstrap


def paired(
    current: dict[str, object], reference: dict[str, object]
) -> dict[str, object]:
    """Keep all queries on a screenshot together in the paired bootstrap."""
    if (
        not current["queries"]
        or current["queries"] != reference["queries"]
        or current["counts"] != reference["counts"]
    ):
        raise ValueError("Grounding queries do not match")
    counts = np.asarray(current["counts"])
    ours = np.asarray(current["hits"])
    native = np.asarray(reference["hits"])
    if (
        counts.ndim != 1
        or counts.size < 2
        or np.any(counts < 1)
        or any(
            a.dtype.kind != "i" or a.shape != counts.shape
            for a in (counts, ours, native)
        )
        or any(np.any((a < 0) | (a > counts)) for a in (ours, native))
    ):
        raise ValueError("Invalid per-screen counts")
    draws = bootstrap.cluster_draws(
        ["screen"] * len(counts), draws=10000, seed=401
    )
    diff = ours - native
    deltas = (draws @ diff) / (draws @ counts)
    return {
        "screens": len(counts),
        "queries": int(counts.sum()),
        "policy": int(ours.sum()),
        "reference": int(native.sum()),
        "delta": float(diff.sum() / counts.sum()),
        "ci95": np.quantile(deltas, [0.025, 0.975]).tolist(),
    }


def main() -> None:
    """Check the online evaluation before comparing the original box API."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = files.read_json(args.audit.parent, args.audit.name)
    online = files.read_json(args.evaluation.parent, args.evaluation.name)
    native = files.read_json(args.reference.parent, args.reference.name)
    step = audit["steps"]["collaboration"]
    if online["step"] != step or online["limit"] != 0:
        raise ValueError("Expected full final evaluation")
    for phase in records.STAGES:
        scores = audit["scores"][phase]["collaboration"]["all"]
        original = json_io.object_map(online["metrics"][phase])
        if not original or any(scores[k] != v for k, v in original.items()):
            raise ValueError(f"Restored scores differ for {phase}")
    if any(audit["identity"][key] != native[key] for key in ("base", "data")):
        raise ValueError("Different model or dataset revisions")
    joint = paired(audit["screens"], native["screens"])
    for key, totals in (
        ("policy", audit["scores"]["grounding"]["collaboration"]["all"]),
        ("reference", native["grounding"]),
    ):
        count = totals["action_and_target_support"]
        if joint["queries"] != count or joint[key] != round(
            totals["action_and_target"] * count
        ):
            raise ValueError("Inconsistent screen and query totals")
    report = {
        "restored": step,
        "train_commit": online["commit"],
        "audit_commit": audit["commit"],
        "reference_without_header": native["no_header"],
        "grounding": joint,
    }
    files.write_json(args.output, report)
    print("PAIRED", json_io.canonical(report), flush=True)


if __name__ == "__main__":
    main()
