"""Replay each stage checkpoint on identical held-out examples."""

import argparse
import collections
import contextlib
from pathlib import Path

import jax
import numpy as np
from numpy.typing import NDArray

from examples.skycua import learn
from examples.skycua import metrics
from examples.skycua import persist
from examples.skycua import records
from examples.skycua import schedule
from examples.skycua import train
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types

type Reports = dict[str, metrics.Report]


def boundaries(steps: list[schedule.Step]) -> dict[str, int]:
    """Map completed phases to their checkpoint cursors."""
    return {step.stage: i for i, step in enumerate(steps, 1)}


def slices(step: schedule.Step) -> dict[str, NDArray[np.bool_]]:
    """Group by visible input or native target, independently of predictions."""
    actual = np.arange(len(step.rows)) < step.valid
    masks = {
        "all": actual,
        "portrait" if step.portrait else "landscape": actual,
    }
    if step.stage != "grounding":
        masks["task"] = actual & np.array(
            [r.prompt.startswith("Act (") for r in step.rows]
        )
        masks["lookup"] = actual & ~masks["task"]
        masks["plan"] = actual & np.array([r.has_plan for r in step.rows])
    targets = np.array([r.action for r in step.rows])
    for code in np.unique(targets[actual]):
        masks["op_" + records.ACTIONS[code]] = actual & (targets == code)
    return {k: v for k, v in masks.items() if v.any()}


def _score(
    run: train.Run,
    phase: str,
    weights: dict[str, types.Parameters],
    screens: metrics.Screens,
) -> dict[str, dict[str, dict[str, float | int]]]:
    reports: dict[str, Reports] = {
        name: collections.defaultdict(metrics.Report) for name in weights
    }
    steps = schedule.batches(
        phase, run.validation[phase], run.recipe.batch_size
    )
    with contextlib.closing(run.stream(steps)) as inputs:
        for step, host in zip(steps, inputs, strict=True):
            encoded = run.encoder(host)
            groups = slices(step)
            for name, params in weights.items():
                pred = jax.device_get(
                    run.model.predict(params, run.base, encoded)
                )
                for group, mask in groups.items():
                    hits = reports[name][group].update(
                        pred, dict(host, valid=mask)
                    )
                    if (
                        phase == "grounding"
                        and name == "collaboration"
                        and group == "all"
                    ):
                        screens.update(
                            step.rows[: step.valid], hits[: step.valid]
                        )
    result = {}
    for name, rows in reports.items():
        result[name] = {k: v.result() for k, v in rows.items()}
        for group in ("all", "task", "plan", "lookup"):
            if group in result[name]:
                scores = result[name][group]
                keys = (
                    "action_and_target",
                    "action_accuracy",
                    "action_macro_recall",
                    "action_point_in_box",
                    "action_point_within_03",
                    "recorded_action",
                    "supported_accuracy",
                    "handoff_precision",
                    "handoff_recall",
                    "absent_recall",
                )
                brief = {
                    k: [round(scores[k], 5), scores[k + "_support"]]
                    for k in keys
                    if scores[k + "_support"]
                }
                print(
                    "MATRIX",
                    name,
                    phase,
                    group,
                    json_io.canonical(brief),
                    flush=True,
                )
    return result


def mismatch(rows: list[records.Record]) -> list[records.Record]:
    """Permute whole queries onto different screens of the same orientation."""
    partners = rows.copy()
    for portrait in (False, True):
        order = sorted(
            (
                i
                for i, row in enumerate(rows)
                if (row.height > row.width) == portrait
            ),
            key=lambda i: rows[i].image,
        )
        split = len(order) // 2
        for i, j in zip(order, order[split:] + order[:split], strict=True):
            if rows[i].image == rows[j].image:
                raise ValueError("Cannot permute the dominant screenshot")
            partners[i] = rows[j]
    return partners


def _controls(
    run: train.Run, params: types.Parameters
) -> dict[str, dict[str, float | int]]:
    """Keep original labels while swapping real images or tokenized prompts."""
    rows = run.validation["grounding"]
    steps = schedule.batches("grounding", rows, run.recipe.batch_size)
    donors = schedule.batches(
        "grounding", mismatch(rows), run.recipe.batch_size
    )
    reports = {
        "other_image": metrics.Report(),
        "other_prompt": metrics.Report(),
    }
    with (
        contextlib.closing(run.stream(steps)) as inputs,
        contextlib.closing(run.stream(donors)) as others,
    ):
        for host, donor in zip(inputs, others, strict=True):
            for name, observed in (
                ("other_image", dict(host, pixels=donor["pixels"])),
                (
                    "other_prompt",
                    dict(host, ids=donor["ids"], lengths=donor["lengths"]),
                ),
            ):
                outputs = run.model.predict(
                    params, run.base, run.encoder(observed)
                )
                reports[name].update_grounding(jax.device_get(outputs), host)
    scores = {k: v.result() for k, v in reports.items()}
    for k, v in scores.items():
        print(
            "CONTROL",
            k,
            v["action_point_in_box"],
            v["predicted_absent"],
            flush=True,
        )
    return scores


def main() -> None:
    """Restore complete training snapshots and report only aggregate scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--gcs")
    args = parser.parse_args()
    if jax.default_backend() != "tpu" or jax.device_count() != 1:
        raise RuntimeError("Expected one free TPU")
    latest = max(
        args.snapshots.glob("step-????????/manifest.json"), default=None
    )
    if latest is None:
        parser.error("Provide the directory containing the 4 stage checkpoints")
    initial = files.read_json(latest.parent, "manifest.json")
    recipe = learn.Recipe(**initial["identity"]["recipe"])
    run = train.Run(args, recipe)
    cursors = boundaries(run.steps)
    template = run.model.initialize()
    weights = {}
    for name, step in cursors.items():
        path = args.snapshots / f"step-{step:08d}"
        _, state = persist.restore(path, template, run.identity)
        weights[name] = state["params"]
        print("RESTORED", name, step, flush=True)
    screens = metrics.Screens()
    report = {
        "commit": run.commit,
        "identity": run.identity,
        "steps": cursors,
        "scores": {
            stage: _score(run, stage, weights, screens)
            for stage in records.STAGES
        },
        "controls": _controls(run, weights["collaboration"]),
    }
    report["screens"] = screens.result()
    path = run.out / "checkpoints.json"
    files.write_json(path, report)
    if args.gcs:
        persist.upload_report(path, args.gcs)
    print("AUDITED", json_io.digest(report), flush=True)


if __name__ == "__main__":
    main()
