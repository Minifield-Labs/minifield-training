"""Replay frozen comparison models on a separate interruption-rich sample."""

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import compare_runs
from examples.turn_detection import cue_inventory
from examples.turn_detection import extra_corpora
from examples.turn_detection import independent
from examples.turn_detection import precision
from examples.turn_detection import teacher_trace
from examples.turn_detection import train_data
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.engine import training_run
from minifield_training.evaluation import bootstrap

VARIANTS = compare_runs.VARIANTS
_GROUPS = (*cue_inventory.TARGETS, "Interruption", "Backchannel", "Pooled")
_FORMAT = "minifield.turn-challenge-score/1"
type Data = dict[str, Any]


def _inputs(root: Path, variant: str) -> Data:
    _, descriptor, _ = compare_runs.inputs(root, variant)
    original = root / "evaluations/comparison"
    record = files.contained_file(original, f"{variant}/metrics.json")
    result = json.loads(record.read_bytes())
    source = compare_runs.source_identity(root, variant, descriptor)
    compare_runs.verify(root, result, source)
    if result["variant"] != variant or not result["independent_decoded"]:
        raise ValueError("Expected complete original comparison")
    data = root / "datasets/challenge"
    raw = files.read_json(data, "raw/manifest.json")
    plan = files.contained_file(data, "selection.json")
    identity = json.loads(plan.read_bytes())["identity"]
    if (
        raw["selection_sha256"] != json_io.digest_file(plan)
        or identity["excluded_sha256"]
        != json_io.digest_file(root / "datasets/raw/manifest.json")
        or identity["raw_sha256"]
        != json_io.digest_file(root / "datasets/independent/raw/manifest.json")
    ):
        raise ValueError("Challenge selection differs from original data")
    return {
        "format": _FORMAT,
        "source": source,
        "comparison_sha256": json_io.digest_file(record),
        "report_sha256": json_io.digest_file(
            files.contained_file(original, "report.md")
        ),
        "manifests": {
            key: json_io.digest_file(
                files.contained_file(data, f"{key}/manifest.json")
            )
            for key in ("full", "onsets", "teacher-labels")
        },
    }


def _counts(trace: Path, data: Path) -> tuple[NDArray[np.int64], Data]:
    predictions = independent.load(trace)
    if set(predictions.groups) != {"turn"}:
        raise ValueError("Expected only the annotated turn corpus")
    labels = extra_corpora.onsets(data)
    metadata = files.read_json(data, "raw/manifest.json")
    cues = files.read_json(data, "onsets/labels.json")
    pairs = sorted(metadata["sessions"])
    strata = collections.Counter(
        row["stratum"] for row in metadata["sessions"].values()
    )
    if strata != {"competitive": 12, "cooperative": 12}:
        raise ValueError("Unexpected challenge selection")
    decoded = teacher_trace.decoded(
        predictions.timeline, data / "teacher-labels", evaluation_only=True
    )
    sessions = predictions.sessions.tolist()
    offsets = predictions.offsets
    target = predictions.labels
    expected = {name + suffix for name in pairs for suffix in ("", "--1")}
    if (
        set(sessions) != expected
        or labels.keys() != expected
        or cues.keys() != expected
    ):
        raise ValueError("Different onset inventory")
    counts = np.zeros((len(_GROUPS), len(pairs), 6), np.int64)
    for i, session in enumerate(sessions):
        start, end = int(offsets[i]), int(offsets[i + 1])
        if not np.array_equal(target[start:end], labels[session]):
            raise ValueError("Challenge trace differs from onset labels")
        cluster = pairs.index(session.removesuffix("--1"))
        steps = independent.cue_steps(
            target[start:end], cues[session]["events"]
        )
        for step, subtype in steps.items():
            kind = _GROUPS.index(subtype)
            index = start + step
            code = target[index]
            t = predictions.teacher[index] == code
            d = decoded[index] == code
            s = predictions.student[index] == code
            counts[kind, cluster] += [1, t, s, t and s, d, d and s]
    counts[4] = counts[0] + counts[1]
    counts[5] = counts[2] + counts[3]
    counts[6] = counts[4] + counts[5]
    policy = independent.bootstrap_policy()
    policy["strata"] = [metadata["sessions"][key]["stratum"] for key in pairs]
    return counts, policy


def resample(policy: Data) -> NDArray[np.int64]:
    """Hold the two sampling quotas constant in every conversation draw."""
    return bootstrap.cluster_draws(
        policy["strata"], draws=policy["draws"], seed=policy["seed"]
    )


def measure(trace: Path, data: Path) -> Data:
    """Compare teacher and student on every selected cue."""
    counts, policy = _counts(trace, data)
    draws = resample(policy)
    groups = {}
    for name, table in zip(_GROUPS, counts, strict=True):
        rows = {}
        for key, columns in (("raw", [0, 1, 2, 3]), ("decoded", [0, 4, 2, 5])):
            rows[key] = independent.paired(
                table[:, columns], draws, min_conversations=3
            )
        steps, teacher, student, _, decoded, _ = table.sum(0).tolist()
        groups[name] = {
            "steps": steps,
            "conversations": rows["raw"]["conversations"],
            "teacher_hits": teacher,
            "decoded_hits": decoded,
            "student_hits": student,
            **rows,
        }
    return {"bootstrap": policy, "groups": groups}


def read(root: Path, variant: str) -> Data:
    """Verify current comparison inputs and the published challenge files."""
    inputs = _inputs(root, variant)
    folder = root / "evaluations/challenge" / variant
    stored = files.read_json(folder, "metrics.json")
    if stored["inputs"] != inputs:
        raise ValueError("Challenge inputs changed")
    for key in ("test.npz", "test.json"):
        if (
            json_io.digest_file(files.contained_file(folder, key))
            != stored["sha256"][key]
        ):
            raise ValueError("Challenge trace changed")
    return stored


def run(root: Path, variant: str, *, platform: str | None = None) -> Data:
    """Atomically publish a fresh score or verify its completed artifacts."""
    if variant not in VARIANTS:
        raise ValueError("Invalid challenge variant")
    parent = root / "evaluations/challenge"
    destination = parent / variant
    if destination.exists():
        return read(root, variant)
    inputs = _inputs(root, variant)
    if platform is not None:
        training_run.require_devices(1, platform)
    data = root / "datasets/challenge"
    records, _ = train_data.read(
        data / "full", 32, 8, mode="full", evaluation_only=True
    )
    model = root / "models/d1-omni"
    trained, _, _ = compare_runs.inputs(root, variant)
    weights = compare_runs.load(variant, trained, model)
    parent.mkdir(parents=True, exist_ok=True)
    with files.staged_directory(destination) as staged:
        precision.score(*weights, records["test"], staged, "test")
        del weights, records
        stored: Data = {
            "inputs": inputs,
            "sha256": {
                k: json_io.digest_file(staged / k)
                for k in ("test.npz", "test.json")
            },
            **measure(staged / "test.npz", data),
        }
        files.write_json(staged / "metrics.json", stored)
    return stored


def _interval(pair: Data) -> str:
    bounds = pair["student_minus_teacher_ci95"]
    if bounds is None:
        return "n/a"
    return f"[{bounds[0]:+.3f},{bounds[1]:+.3f}]"


def summary(root: Path) -> list[str]:
    """Recheck each saved result and build short notebook display blocks."""
    rows = {}
    for name in VARIANTS:
        stored = read(root, name)
        checked = measure(
            root / "evaluations/challenge" / name / "test.npz",
            root / "datasets/challenge",
        )
        if any(stored[k] != v for k, v in checked.items()):
            raise ValueError("Challenge measurements changed")
        rows[name] = checked["groups"]
    result = [
        "Supplementary challenge, 24 conversations selected for interruption "
        "counts. Both speakers stay together. Hits share the cue denominator. "
        "Intervals are paired 95% bootstrap differences in proportions, "
        "student minus each teacher reference. Fewer than 3 contributing "
        "conversations give no interval. Results are descriptive."
    ]
    for group in _GROUPS:
        first = rows["A"][group]
        steps = first["steps"]
        count = first["conversations"]
        teacher = first["teacher_hits"]
        decoded = first["decoded_hits"]
        header = (
            f"{group}, {steps} cues in {count} conversations\n"
            f"Teacher hits raw {teacher}, decoded {decoded}\n"
            "Model    Hits   vs raw CI95       vs decoded CI95"
        )
        block = header
        for name, sections in rows.items():
            item = sections[group]
            if any(
                item[key] != first[key]
                for key in (
                    "steps",
                    "conversations",
                    "teacher_hits",
                    "decoded_hits",
                )
            ):
                raise ValueError(
                    f"Challenge reference differs for {name} in {group}"
                )
            hits = item["student_hits"]
            raw_ci = _interval(item["raw"])
            decoded_ci = _interval(item["decoded"])
            line = f"{name:<8} {hits:>4}   {raw_ci:<17} {decoded_ci}"
            if len(block) + len(line) + 1 > 450:
                result.append(block)
                block = header
            block += "\n" + line
        result.append(block)
    return result


def main() -> None:
    """Score one model per accelerator process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--platform", choices=("tpu", "gpu"), default="tpu")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    result = run(args.root, args.variant, platform=args.platform)
    print(args.variant, result["groups"]["Pooled"]["student_hits"], flush=True)


if __name__ == "__main__":
    main()
