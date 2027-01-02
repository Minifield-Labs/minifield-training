"""Check native D1 decisions on the public JevBench items."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from minifield_training.artifacts import files
from minifield_training.core import json_io

REVISION = "3cd93f656d066de417f3f3b3d4163fb7e53ece29"
_DIGESTS = {
    "easy": "231df3c2c8e88a1a8c137ebe85de96ba70fabd330849098ac7b3c52c70b7172b",
    "original": (
        "5c2414edb3006b8bfcb70fda433f0f9ca015759433849f8d3104328a1f7c4180"
    ),
    "hard": "89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb",
}


def request(row: dict[str, Any]) -> tuple[object, dict[str, object]]:
    """Exclude expected answers, metadata and label order from the input."""
    return row["state"], {"item": row["question"]}


def score(row: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    """Score the likeliest label under the original question type."""
    labels = row["labels"]
    expected = str(row["expected"])
    if answer["type"] != row["question"]["type"] or expected not in labels:
        raise ValueError("Mismatched decision type or reference")
    if answer["type"] == "noul":
        yes = answer["noul"]
        probs = {"no": 1 - yes, "yes": yes}
    else:
        probs = answer["probabilities"]
    if set(labels) != set(probs) or len(labels) != len(probs):
        raise ValueError("Unexpected decision labels")
    vector = np.asarray([probs[k] for k in labels], np.float64)
    if (
        not np.isfinite(vector).all()
        or np.any((vector < 0) | (vector > 1))
        or not np.isclose(vector.sum(), 1.0, atol=1e-5)
    ):
        raise ValueError("Invalid decision probabilities")
    index = int(vector.argmax())
    return {
        "correct": labels[index] == expected,
        "prediction": index,
        "probabilities": vector.tolist(),
    }


def changes(
    tiers: dict[str, list[dict[str, Any]]], reference: dict[str, Any]
) -> dict[str, object]:
    """Compare the same public rows with their original native predictions."""
    if (
        reference["revision"] != REVISION
        or tiers.keys() != reference["tiers"].keys()
    ):
        raise ValueError("Mismatched decision suite")
    result: dict[str, object] = {}
    for name, records in tiers.items():
        gained = lost = flips = 0
        distance = 0.0
        for row, base in zip(records, reference["tiers"][name], strict=True):
            gained += int(row["correct"] and not base["correct"])
            lost += int(base["correct"] and not row["correct"])
            flips += int(row["prediction"] != base["prediction"])
            distance += (
                sum(
                    abs(a - b)
                    for a, b in zip(
                        row["probabilities"], base["probabilities"], strict=True
                    )
                )
                / 2
            )
        result[name] = {
            "gained": gained,
            "lost": lost,
            "flips": flips,
            "mean_total_variation": distance / len(records),
        }
    return result


def evaluate(
    model: Any, root: Path, size: int, versus: Path | None
) -> dict[str, object]:
    """Keep state and question visible. Score each answer afterwards."""
    tiers = {}
    for tier, digest in _DIGESTS.items():
        path = files.contained_file(root, tier + ".jsonl")
        if json_io.digest_file(path) != digest:
            raise ValueError(f"Unexpected {tier} decisions")
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        results: list[dict[str, Any]] = []
        for start in range(0, len(rows), size):
            chunk = rows[start : start + size]
            requests = [request(r) for r in chunk]
            answers = model.system_one_batch(requests, set_size=1)
            results.extend(
                score(r, a["answers"]["item"])
                for r, a in zip(chunk, answers, strict=True)
            )
        hits = sum(r["correct"] for r in results)
        print("DECISIONS", tier, hits, len(results), flush=True)
        tiers[tier] = results
    report: dict[str, object] = {"revision": REVISION, "tiers": tiers}
    if versus:
        baseline = files.read_json(versus.parent, versus.name)
        report["changes"] = changes(tiers, baseline["decisions"])
    return report
