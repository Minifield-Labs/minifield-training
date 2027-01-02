"""Isolate operation selection from localization and argument prediction."""

import collections
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from examples.skycua import metrics
from examples.skycua import records
from minifield_training.kernels import linear
from minifield_training.kernels import types


def _average_precision(
    scores: NDArray[np.float32], actual: NDArray[np.bool_]
) -> float:
    """Accumulate recall increments at distinct score thresholds."""
    order = np.argsort(-scores)
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    hits = np.cumsum(actual[order])[ends]
    precision = hits / (ends + 1)
    return float(np.dot(precision, np.diff(hits, prepend=0)) / hits[-1])


def click_probe(
    logits: NDArray[np.float32],
    actual: NDArray[np.int32],
    other: NDArray[np.bool_],
) -> dict[str, int]:
    """Reduce click odds by one fifth while holding every other field fixed."""
    click = records.ACTIONS.index("click")
    shifted = logits.copy()
    shifted[:, click] += np.log(0.8)
    original = logits.argmax(axis=1)
    chosen = shifted.argmax(axis=1)
    correct = chosen == actual
    complete = correct & other
    return {
        "flips": int((chosen != original).sum()),
        "calls": int((chosen == click).sum()),
        "operations": int(correct.sum()),
        "gained": int((complete & (original != actual)).sum()),
        "lost": int(((original == actual) & other & ~correct).sum()),
        "complete": int(complete.sum()),
    }


def retrieval(
    logp: NDArray[np.float32],
    actual: NDArray[np.int32],
    other: NDArray[np.bool_],
) -> dict[str, dict[str, int]]:
    """Rank keyboard requests under fixed false-positive limits."""
    key, shortcut = records.KEY_ACTIONS
    needed = np.isin(actual, records.KEY_ACTIONS)
    scores = np.logaddexp(logp[:, key], logp[:, shortcut])
    negatives = np.sort(scores[~needed])[::-1]
    limits = {len(negatives) // divisor for divisor in (200, 100, 50)}
    report = {}
    for limit in sorted(limits | {27}):
        cutoff = negatives[limit] if limit < len(negatives) else -np.inf
        routed = scores > cutoff
        row = {"false_positives": int((routed & ~needed).sum())}
        for code in records.KEY_ACTIONS:
            hit = routed & (actual == code)
            name = records.ACTIONS[code]
            row[name] = int(hit.sum())
            row[name + "_payload"] = int((hit & other).sum())
        report[str(limit)] = row
    return report


def keyboard(
    logp: NDArray[np.float32],
    actual: NDArray[np.int32],
    other: NDArray[np.bool_],
    confidence: NDArray[np.float32],
) -> dict[str, float | int]:
    """Test a merged keyboard operation with the original key prediction."""
    key, shortcut = records.KEY_ACTIONS
    needed = np.isin(actual, records.KEY_ACTIONS)
    if not needed.any():
        return {}
    combined = np.logaddexp(logp[:, key], logp[:, shortcut])
    winner = logp.argmax(axis=1)
    selected = np.isin(winner, records.KEY_ACTIONS)
    merged = selected | (combined > logp.max(axis=1))
    correct = (winner == actual) & other
    return {
        "support": int(needed.sum()),
        "operation_ap": _average_precision(combined, needed),
        "payload_confidence_ap": _average_precision(confidence, needed),
        "selected": int((needed & selected).sum()),
        "selected_complete": int((needed & selected & other).sum()),
        "false_positives": int((~needed & selected).sum()),
        "complete": int((needed & correct).sum()),
        "merged_selected": int((needed & merged).sum()),
        "merged_false_positives": int((~needed & merged).sum()),
        "merged_complete": int((needed & merged & other).sum()),
        "merged_all": int(np.where(merged, needed & other, correct).sum()),
    }


@dataclasses.dataclass
class Capture:
    """Keep only the Act features and independent decision checks in memory."""

    head: jax.Array
    targets: dict[str, collections.Counter[str]] = dataclasses.field(
        default_factory=dict
    )
    slots: list[types.HostArray] = dataclasses.field(default_factory=list)
    logits: list[types.HostArray] = dataclasses.field(default_factory=list)
    confidence: list[NDArray[np.float32]] = dataclasses.field(
        default_factory=list
    )
    probabilities: list[NDArray[np.float32]] = dataclasses.field(
        default_factory=list
    )
    checks: list[NDArray[np.int32]] = dataclasses.field(default_factory=list)

    def locate(
        self,
        stage: str,
        outputs: types.HostBatch,
        labels: types.HostBatch,
        mask: NDArray[np.bool_],
    ) -> None:
        """Bound the number of recoverable start locations per patch."""
        grid = np.asarray(outputs["grid"], np.float32)
        y, x = np.divmod(outputs["patches"], int(grid[0]))
        cell = np.stack([x, y], -1).astype(np.float32)
        box = labels["box"].astype(np.float32)
        boxed = np.asarray((box >= 0).all(axis=1), np.bool_)
        point = labels["point"].astype(np.float32)
        start = np.where(boxed[:, None], box[:, :2], point)[:, None]
        stop = np.where(boxed[:, None], box[:, 2:], point)[:, None]
        radius = (~boxed[:, None]).astype(np.float32) * metrics.POINT_TOLERANCE

        def reachable(
            low: NDArray[np.float32], high: NDArray[np.float32]
        ) -> NDArray[np.bool_]:
            gap = np.maximum(np.maximum(start - high, low - stop), 0)
            return np.asarray(np.linalg.norm(gap, axis=-1) <= radius, np.bool_)

        guess = outputs["point"][:, None].astype(np.float32)
        hit = reachable(guess, guess)[:, 0]
        choices = reachable(cell / grid, (cell + 1) / grid)
        same = choices[:, 0]
        near = reachable((cell[:, :1] - 1) / grid, (cell[:, :1] + 2) / grid)[
            :, 0
        ]
        valid = mask & labels["valid"].astype(bool) & (point >= 0).all(axis=1)
        small = ((box[:, 2:] - box[:, :2]) * grid < 1).any(axis=1)
        for name, subset in (
            ("point", ~boxed),
            ("small", boxed & small),
            ("large", boxed & ~small),
            (
                "right_click",
                labels["action"] == records.ACTIONS.index("right_click"),
            ),
        ):
            active = valid & subset
            if not active.any():
                continue
            counter = self.targets.setdefault(
                stage + "/" + name, collections.Counter()
            )
            far = active & ~hit & ~near
            counter.update(
                rows=int(active.sum()),
                hit=int((active & hit).sum()),
                offset=int((active & ~hit & same).sum()),
                adjacent=int((active & ~hit & ~same & near).sum()),
                far=int(far.sum()),
                far_top_five=int((far & choices.any(axis=1)).sum()),
            )

    def add(
        self,
        outputs: types.HostBatch,
        labels: types.HostBatch,
        mask: NDArray[np.bool_],
        complete: NDArray[np.bool_],
    ) -> None:
        """Score the other fields with the recorded operation supplied."""
        valid = mask & labels["valid"].astype(bool)
        actual = labels["action"]
        fixed = dict(outputs, action=actual)
        spatial = metrics.Report().update_grounding(fixed, labels)
        rest = metrics.Report().update(fixed, labels)
        self.slots.append(outputs["slot"][valid])
        self.logits.append(outputs["operation_logits"][valid])
        self.confidence.append(
            np.asarray(outputs["key_confidence"][valid], np.float32)
        )
        results = np.stack([actual, outputs["action"], spatial, rest, complete])
        self.checks.append(results[:, valid].astype(np.int32))
        self.probabilities.append(
            np.stack(
                [
                    outputs["action_probability"][valid],
                    outputs["patch_probability"][valid],
                ]
            ).astype(np.float32)
        )

    def ranked_clicks(
        self, limits: tuple[int, ...] = (200, 500, 1000)
    ) -> dict[str, object]:
        """Rank proposed clicks without exposing outcomes to the selection."""
        if any(n < 0 for n in limits):
            raise ValueError("Negative click limit")
        actual, chosen, _, _, success = np.concatenate(self.checks, axis=1)
        click = records.ACTIONS.index("click")
        calls = chosen == click
        correct = actual[calls] == click
        complete = success[calls].astype(bool)
        op, patch = np.concatenate(self.probabilities, axis=1)[:, calls]
        if not all(np.all((p >= 0) & (p <= 1)) for p in (op, patch)):
            raise ValueError("Invalid confidence for a predicted click")

        def counts(selected: NDArray[np.bool_]) -> dict[str, int]:
            return {
                "calls": int(selected.sum()),
                "operations": int((selected & correct).sum()),
                "complete": int((selected & complete).sum()),
            }

        report: dict[str, object] = {
            "tasks": int(actual.size),
            "all": counts(np.ones_like(correct)),
        }
        for name, score in (
            ("operation", op),
            ("patch", patch),
            ("product", op * patch),
        ):
            ordered = np.sort(score)[::-1]
            report[name] = {
                str(n): counts(
                    score > (ordered[n] if n < len(score) else -np.inf)
                )
                for n in limits
            }
        return report

    def score(self, head: jax.Array) -> dict[str, object]:
        """Apply one operation matrix. Leave all other outputs unchanged."""
        slots = jnp.asarray(np.concatenate(self.slots))
        if head.shape != (len(records.ACTIONS), slots.shape[1]):
            raise ValueError("Wrong operation matrix shape")
        norms = np.linalg.norm(np.asarray(head), axis=1)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Invalid operation matrix norm")
        original = jnp.asarray(np.concatenate(self.logits), jnp.float32)
        replay = linear.full_linear(slots, self.head).astype(jnp.float32)
        if original.shape != replay.shape or not np.isfinite(replay).all():
            raise ValueError("Invalid operation replay")
        scores = original
        if head is not self.head:
            swapped = linear.full_linear(slots, head).astype(jnp.float32)
            scores = original + (swapped - replay)
        raw = np.asarray(scores)
        logp = np.asarray(jax.nn.log_softmax(scores))
        equal = np.asarray(jax.nn.log_softmax(scores * (norms.mean() / norms)))
        if not np.isfinite(logp).all() or not np.isfinite(equal).all():
            raise ValueError("Nonfinite operation probabilities")
        expected, chosen, spatial, other, complete = np.concatenate(
            self.checks, axis=1
        )
        rank = np.argsort(-raw, axis=1, kind="stable")
        predicted = rank[:, 0]
        hit = predicted == expected
        success = hit & other.astype(bool)
        if head is self.head and not (
            np.array_equal(chosen, predicted)
            and np.array_equal(complete, success)
        ):
            raise ValueError("Operation replay changed original decisions")
        classes = {}
        for code in np.unique(expected):
            mask = expected == code
            selected = predicted == code
            classes[records.ACTIONS[code]] = {
                "support": int(mask.sum()),
                "correct": int(hit[mask].sum()),
                "false_positives": int((selected & ~mask).sum()),
                "top_two": int((rank[mask, :2] == code).sum()),
                "average_precision": _average_precision(logp[:, code], mask),
                "raw_ap": _average_precision(raw[:, code], mask),
                "equal_norm_ap": _average_precision(equal[:, code], mask),
                "locations": int(spatial[mask].sum()),
                "other_fields": int(other[mask].sum()),
                "complete": int(success[mask].sum()),
                "predictions": collections.Counter(
                    records.ACTIONS[i] for i in predicted[mask]
                ),
                "head_norm": float(norms[code]),
            }
        return {
            "rows": int(expected.size),
            "reprojection_flips": int(
                np.count_nonzero(np.asarray(replay).argmax(axis=1) != chosen)
            ),
            "reprojection_max_error": float(
                jnp.max(jnp.abs(original - replay))
            ),
            "operations": int(hit.sum()),
            "complete": int(success.sum()),
            "classes": classes,
            "click_probe": click_probe(raw, expected, other.astype(bool)),
            "retrieval": retrieval(logp, expected, other.astype(bool)),
            "keyboard": keyboard(
                logp,
                expected,
                other.astype(bool),
                np.concatenate(self.confidence),
            ),
        }


def compare(parent: Capture, updated: Capture) -> dict[str, dict[str, object]]:
    """Cross the two operation heads and feature sets on matched tasks."""
    if not np.array_equal(
        np.concatenate(parent.checks, axis=1)[0],
        np.concatenate(updated.checks, axis=1)[0],
    ):
        raise ValueError("Mismatched action sequence")
    return {
        "parent": parent.score(parent.head),
        "updated": updated.score(updated.head),
        "parent_with_updated_head": parent.score(updated.head),
        "updated_with_parent_head": updated.score(parent.head),
    }
