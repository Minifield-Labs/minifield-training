"""Paired decision quality and drift against the first-pass policy."""

import argparse
import collections
import contextlib
import dataclasses
from pathlib import Path

import jax
import numpy as np
from numpy.typing import NDArray

from examples.skycua import audit
from examples.skycua import choices
from examples.skycua import compare
from examples.skycua import learn
from examples.skycua import metrics
from examples.skycua import objective
from examples.skycua import records
from examples.skycua import schedule
from examples.skycua import train
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types


@dataclasses.dataclass(frozen=True)
class Decisions:
    """Per-row log action probabilities and complete decision outcomes."""

    logp: NDArray[np.float64]
    correct: NDArray[np.bool_]
    point: NDArray[np.float32]


@dataclasses.dataclass
class Change:
    """Match individual wins and regressions on the fixed validation order."""

    total: int = 0
    lost: int = 0
    gained: int = 0
    changed: int = 0
    divergence: float = 0.0
    displacement: float = 0.0
    points: int = 0
    actions: collections.Counter[int] = dataclasses.field(
        default_factory=collections.Counter
    )

    def update(
        self, old: Decisions, new: Decisions, mask: NDArray[np.bool_]
    ) -> None:
        """Measure model drift only on actual members of this group."""
        self.total += int(mask.sum())
        self.lost += int(np.count_nonzero(mask & old.correct & ~new.correct))
        self.gained += int(np.count_nonzero(mask & ~old.correct & new.correct))
        p, q = old.logp[mask], new.logp[mask]
        self.changed += int(np.count_nonzero(p.argmax(1) != q.argmax(1)))
        self.divergence += float(np.sum(np.exp(p) * (p - q)))
        self.actions.update(q.argmax(1).tolist())
        spatial = mask & (old.point[:, 0] >= 0)
        self.points += int(spatial.sum())
        self.displacement += float(
            np.linalg.norm(
                new.point[spatial] - old.point[spatial], axis=1
            ).sum()
        )

    def result(self) -> dict[str, float | int]:
        """Report counts plus the forward KL divergence in nats per decision."""
        if not self.total:
            raise ValueError("No observations in comparison")
        return {
            "rows": self.total,
            "lost": self.lost,
            "gained": self.gained,
            "top_operation_share": max(self.actions.values()) / self.total,
            "points": self.points,
            "mean_point_shift": self.displacement / max(self.points, 1),
            "changed_operation": self.changed,
            "mean_kl": self.divergence / self.total,
        }


class Review:
    """Keep one fixed compact baseline and never feed it to training."""

    def __init__(
        self,
        run: train.Run,
        learner: learn.Learner,
        *,
        recipe: learn.Recipe | None = None,
    ) -> None:
        self.run = run
        self.learner = learner
        self.recipe = recipe or learner.recipe
        self.parent: dict[tuple[str, int], Decisions] = {}
        self.captures: dict[int, choices.Capture] = {}
        self.classify = jax.jit(self._classify)

    def baseline(
        self,
        original: learn.Recipe,
        policy: types.Parameters,
        audit_report: dict[str, object],
    ) -> dict[str, object]:
        """Verify the first pass at its original size before measuring drift."""
        audit_review = self
        if self.recipe.size != original.size:
            audit_review = Review(self.run, self.learner, recipe=original)
        args = (0, self.run.encoder, self.run.base, policy)
        results = audit_review.evaluate(*args)
        verify(results, audit_report)
        return results if audit_review is self else self.evaluate(*args)

    def _classify(
        self,
        policy: types.Parameters,
        language: types.Parameters,
        inputs: types.DeviceBatch,
    ) -> types.DeviceBatch:
        scores = self.learner.scores(policy, language, inputs)
        result = objective.decode(scores, inputs["grid"])
        result["logp"] = jax.nn.log_softmax(scores["action"])
        if self.run.args.evaluate_only:
            result["slot"] = scores["slot"]
            result["operation_logits"] = scores["action"]
            result["key_confidence"] = jax.nn.softmax(scores["key"]).max(axis=1)
            result["grid"] = inputs["grid"]
            result["patches"] = jax.lax.top_k(scores["patch"][:, 0], 5)[1]
        return result

    def stage(
        self,
        phase: str,
        encoder: learn.Encoder,
        language: types.Parameters,
        policy: types.Parameters,
        capture: choices.Capture | None = None,
    ) -> dict[str, dict[str, object]]:
        """Score the whole split. Keep Act and Find groups separate."""
        batches = schedule.batches(
            phase, self.run.validation[phase], self.recipe.batch_size
        )
        reports = collections.defaultdict[str, metrics.Report](metrics.Report)
        changes = collections.defaultdict[str, Change](Change)
        screens = collections.defaultdict[str, metrics.Screens](metrics.Screens)
        with contextlib.closing(
            self.run.stream(batches, recipe=self.recipe)
        ) as inputs:
            for index, (step, host) in enumerate(
                zip(batches, inputs, strict=True)
            ):
                predictions = jax.device_get(
                    self.classify(policy, language, encoder(host))
                )
                logp = np.asarray(predictions["logp"], np.float64)
                if not np.isfinite(logp).all():
                    raise FloatingPointError("Invalid operation distribution")
                groups = audit.slices(step)
                hits = reports["all"].update(predictions, host)
                if capture is not None:
                    if phase == "grounding":
                        capture.locate(phase, predictions, host, groups["all"])
                    elif "task" in groups:
                        capture.locate(phase, predictions, host, groups["task"])
                        capture.add(predictions, host, groups["task"], hits)
                point = np.where(
                    host["point"] >= 0, predictions["point"], -1.0
                ).astype(np.float32)
                if not np.isfinite(point).all():
                    raise FloatingPointError("Invalid predicted point")
                current = Decisions(logp, hits, point)
                original = self.parent.setdefault((phase, index), current)
                for group, mask in groups.items():
                    if group != "all":
                        reports[group].update(
                            predictions, dict(host, valid=mask)
                        )
                    changes[group].update(original, current, mask)
                    if group in ("all", "task", "plan"):
                        screens[group].update(
                            [step.rows[i] for i in np.flatnonzero(mask)],
                            hits[mask],
                        )
        return {
            group: {
                "metrics": report.result(),
                "drift": changes[group].result(),
                **(
                    {"screens": screens[group].result()}
                    if group in screens
                    else {}
                ),
            }
            for group, report in reports.items()
        }

    def evaluate(
        self,
        step: int,
        encoder: learn.Encoder,
        language: types.Parameters,
        policy: types.Parameters,
    ) -> dict[str, object]:
        """Measure each checkpoint against the same initial decisions."""
        results: dict[str, object] = {}
        if self.run.args.evaluate_only:
            self.captures[step] = choices.Capture(policy["action"])
        for phase in records.STAGES:
            capture = (
                self.captures.get(step)
                if phase in ("grounding", "action")
                else None
            )
            splits = self.stage(phase, encoder, language, policy, capture)
            results[phase] = splits
            name = "task" if "task" in splits else "all"
            group = splits[name]
            scores = json_io.object_map(group["metrics"])
            brief = {
                key: scores[key]
                for key in (
                    "recorded_action",
                    "action_macro_recall",
                    "action_accuracy",
                    "action_and_target",
                )
            }
            print(
                "RETENTION",
                step,
                phase,
                name,
                json_io.canonical({"drift": group["drift"], **brief}),
                flush=True,
            )
        return results


def verify(results: dict[str, object], audit_report: dict[str, object]) -> None:
    """Block any update if the parent fails the independent checkpoint audit."""
    scores = json_io.object_map(audit_report["scores"])
    for phase in records.STAGES:
        original = json_io.object_map(scores[phase])["collaboration"]
        current = json_io.object_map(results[phase])
        measured = {
            k: json_io.object_map(v)["metrics"] for k, v in current.items()
        }
        if original != measured:
            raise ValueError(f"Parent scores differ for {phase}")
    grounding = json_io.object_map(results["grounding"])
    if (
        json_io.object_map(grounding["all"])["screens"]
        != audit_report["screens"]
    ):
        raise ValueError("Parent grounding decisions differ by screen")


def _match(report: dict[str, object], mode: str) -> str:
    identity = json_io.object_map(report["identity"]).copy()
    spec = json_io.object_map(identity.pop("continuation"))
    if spec["mode"] != mode:
        raise ValueError(f"Expected {mode} results")
    return json_io.digest([identity, spec["order_seed"], spec["parent"]])


def _screens(report: dict[str, object]) -> dict[str, dict[str, object]]:
    scores = json_io.object_map(report["scores"])
    return {
        f"{stage}/{name}": json_io.object_map(
            json_io.object_map(part)["screens"]
        )
        for stage in records.STAGES
        for name, part in json_io.object_map(scores[stage]).items()
        if name in ("all", "task", "plan")
    }


def paired(
    parent: dict[str, object],
    control: dict[str, object],
    candidate: dict[str, object],
) -> dict[str, object]:
    """Compare corresponding decisions, preserving screenshot clusters."""
    if (
        parent["step"] != 0
        or candidate["step"] != control["step"]
        or not candidate["step"]
    ):
        raise ValueError("Expected step zero and two matched checkpoints")
    if _match(parent, "full") != _match(candidate, "full") or _match(
        candidate, "full"
    ) != _match(control, "lora"):
        raise ValueError("Different parent, order or training settings")
    base, low, dense = map(_screens, (parent, control, candidate))
    reports = {
        group: {
            "full_parent": compare.paired(dense[group], ref),
            "control_parent": compare.paired(low[group], ref),
            "full_control": compare.paired(dense[group], low[group]),
        }
        for group, ref in base.items()
    }
    return {"step": candidate["step"], "comparisons": reports}


def _canvas(report: dict[str, object]) -> tuple[str, dict[str, object]]:
    identity = json_io.object_map(report["identity"]).copy()
    recipe = json_io.object_map(identity["recipe"]).copy()
    size = [recipe.pop("width"), recipe.pop("height")]
    scoring = identity.pop("score_size", size)
    identity["recipe"] = recipe
    return json_io.digest(identity), {"train": size, "score": scoring}


def scale(
    control: dict[str, object], candidate: dict[str, object]
) -> dict[str, object]:
    """Compare two canvases at a matched step with equal training settings."""
    original, before = _canvas(control)
    updated, after = _canvas(candidate)
    if original != updated or control["step"] != candidate["step"]:
        raise ValueError("Scale comparison requires a matched training run")
    if before == after:
        raise ValueError("Identical canvas sizes")
    return _contrast(control, candidate, before, after)


def matcher(
    control: dict[str, object], candidate: dict[str, object]
) -> dict[str, object]:
    """Compare a learned matcher with a matched control."""
    trained = json_io.object_map(candidate["identity"])
    if (
        trained.get("matcher") != "four-head-v1"
        or "ablate" in trained
        or not control["step"]
        or control["step"] != candidate["step"]
    ):
        raise ValueError("Expected matched steps with a learned matcher")
    plain = trained.copy()
    plain.pop("matcher")
    for name, expected in (
        ("unchanged", plain),
        ("off", dict(trained, ablate="off")),
        ("uniform", dict(trained, ablate="uniform")),
    ):
        if control["identity"] == expected:
            return _contrast(control, candidate, name, "four-head-v1")
    raise ValueError("Expected matched settings and one control")


def _contrast(
    control: dict[str, object],
    candidate: dict[str, object],
    before: object,
    after: object,
) -> dict[str, object]:
    base, current = _screens(control), _screens(candidate)
    if base.keys() != current.keys():
        raise ValueError("Different validation groups")
    return {
        "step": candidate["step"],
        "control": before,
        "candidate": after,
        "comparisons": {
            k: compare.paired(current[k], v) for k, v in base.items()
        },
    }


def main() -> None:
    """Report complete-decision changes in a matched continuation."""
    parser = argparse.ArgumentParser(description=__doc__)
    match = parser.add_mutually_exclusive_group(required=True)
    match.add_argument("--parent", type=Path)
    match.add_argument("--scale", action="store_true")
    match.add_argument("--matcher", action="store_true")
    for role in ("control", "candidate", "output"):
        parser.add_argument("--" + role, type=Path, required=True)
    args = parser.parse_args()
    control, candidate = (
        files.read_json(p.parent, p.name)
        for p in (args.control, args.candidate)
    )
    if args.scale:
        comparison = scale(control, candidate)
    elif args.matcher:
        comparison = matcher(control, candidate)
    else:
        parent = files.read_json(args.parent.parent, args.parent.name)
        comparison = paired(parent, control, candidate)
    files.write_json(args.output, comparison)
    for group, values in json_io.object_map(comparison["comparisons"]).items():
        print("PAIRED", group, json_io.canonical(values))


if __name__ == "__main__":
    main()
