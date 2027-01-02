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


@dataclasses.dataclass
class Capture:
    """Keep only the Act features and independent decision checks in memory."""

    head: jax.Array
    slots: list[types.HostArray] = dataclasses.field(default_factory=list)
    checks: list[NDArray[np.int32]] = dataclasses.field(default_factory=list)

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
        results = np.stack([actual, outputs["action"], spatial, rest, complete])
        self.checks.append(results[:, valid].astype(np.int32))

    def score(self, head: jax.Array) -> dict[str, object]:
        """Apply one operation matrix. Leave all other outputs unchanged."""
        slots = jnp.asarray(np.concatenate(self.slots))
        if head.shape != (len(records.ACTIONS), slots.shape[1]):
            raise ValueError("Wrong operation matrix shape")
        norms = np.linalg.norm(np.asarray(head), axis=1)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Invalid operation matrix norm")
        scores = linear.full_linear(slots, head).astype(jnp.float32)
        raw = np.asarray(scores)
        logp = np.asarray(jax.nn.log_softmax(scores))
        equal = np.asarray(jax.nn.log_softmax(scores * (norms.mean() / norms)))
        if not np.isfinite(logp).all():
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
            "operations": int(hit.sum()),
            "complete": int(success.sum()),
            "classes": classes,
        }


def compare(parent: Capture, updated: Capture) -> dict[str, object]:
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
