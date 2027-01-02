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
        masks["plan"] = actual & np.array([r.has_plan for r in step.rows])
    targets = np.array([r.action for r in step.rows])
    for code in np.unique(targets[actual]):
        masks["op_" + records.ACTIONS[code]] = actual & (targets == code)
    return {k: v for k, v in masks.items() if v.any()}


def _score(
    run: train.Run,
    phase: str,
    weights: dict[str, types.Parameters],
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
                    reports[name][group].update(pred, dict(host, valid=mask))
    result = {}
    for name, rows in reports.items():
        result[name] = {k: v.result() for k, v in rows.items()}
        for group in ("all", "task", "plan"):
            if group in result[name]:
                scores = result[name][group]
                keys = (
                    "action_accuracy_support",
                    "action_accuracy",
                    "action_macro_recall",
                    "action_point_in_box",
                    "action_point_within_03",
                    "recorded_action",
                    "absent_recall",
                )
                brief = {k: round(scores[k], 5) for k in keys}
                print(
                    "MATRIX",
                    name,
                    phase,
                    group,
                    json_io.canonical(brief),
                    flush=True,
                )
    return result


def _controls(
    run: train.Run, params: types.Parameters
) -> dict[str, dict[str, float | int]]:
    """Measure the final grounding policy with either input removed."""
    rows = run.validation["grounding"]
    steps = schedule.batches("grounding", rows, run.recipe.batch_size)
    reports = {
        "gray_image": metrics.Report(),
        "generic_prompt": metrics.Report(),
    }
    ids = run.tokenizer.encode(
        "Find the control.", add_special_tokens=False
    ).ids
    with contextlib.closing(run.stream(steps)) as inputs:
        for host in inputs:
            blank = run.encoder(
                dict(host, pixels=np.full_like(host["pixels"], 127))
            )
            words = run.encoder(host)
            words["ids"] = jax.device_put(
                np.broadcast_to(
                    np.pad(
                        np.asarray(ids, np.int32),
                        (0, run.recipe.length - len(ids)),
                    ),
                    host["ids"].shape,
                )
            )
            words["lengths"] = jax.device_put(
                np.full_like(host["lengths"], len(ids))
            )
            for name, observed in (
                ("gray_image", blank),
                ("generic_prompt", words),
            ):
                outputs = run.model.predict(params, run.base, observed)
                reports[name].update_grounding(jax.device_get(outputs), host)
    scores = {k: v.result() for k, v in reports.items()}
    for k, v in scores.items():
        print("CONTROL", k, v["action_point_in_box"], flush=True)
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
    report = {
        "commit": run.commit,
        "identity": run.identity,
        "steps": cursors,
        "scores": {
            stage: _score(run, stage, weights) for stage in records.STAGES
        },
        "controls": _controls(run, weights["collaboration"]),
    }
    path = run.out / "checkpoints.json"
    files.write_json(path, report)
    if args.gcs:
        persist.upload_report(path, args.gcs)
    print("AUDITED", json_io.digest(report), flush=True)


if __name__ == "__main__":
    main()
