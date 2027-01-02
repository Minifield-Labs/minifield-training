"""Accumulate SkyCUA evaluation scores without retaining observations."""

import collections
import dataclasses

import numpy as np
from numpy.typing import NDArray

from examples.skycua import records
from minifield_training.core import json_io
from minifield_training.kernels import types

POINT_TOLERANCE = 0.03
_ABSENT = records.ACTIONS.index("absent")
_DRAG = records.ACTIONS.index("drag")


def _iou(
    guess: NDArray[np.float32], target: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Compute per-row IoU for xyxy boxes, scoring inverted boxes as zero."""
    low = np.maximum(guess[:, :2], target[:, :2])
    high = np.minimum(guess[:, 2:], target[:, 2:])
    overlap = np.maximum(high - low, 0).prod(axis=1)
    area = np.maximum(guess[:, 2:] - guess[:, :2], 0).prod(axis=1)
    union = area + (target[:, 2:] - target[:, :2]).prod(axis=1) - overlap
    result = np.zeros(len(target), dtype=np.float32)
    np.divide(overlap, union, out=result, where=union > 0)
    return result


class Screens:
    """Collect joint grounding counts by screenshot across different batches."""

    def __init__(self) -> None:
        self._queries: list[str] = []
        self._correct = collections.Counter[str]()
        self._count = collections.Counter[str]()

    def update(
        self, rows: list[records.Record], hits: NDArray[np.bool_]
    ) -> None:
        """Count only real rows and bind results to the same parsed queries."""
        for row, hit in zip(rows, hits, strict=True):
            self._queries.append(json_io.digest(dataclasses.asdict(row)))
            self._count[row.image] += 1
            self._correct[row.image] += int(hit)

    def result(self) -> dict[str, object]:
        """Exclude screenshot IDs and prompts from the published counters."""
        ids = sorted(self._count)
        return {
            "queries": json_io.digest(sorted(self._queries)),
            "counts": [self._count[k] for k in ids],
            "hits": [self._correct[k] for k in ids],
        }


class Report:
    """Pool valid labels across batches with a denominator for every score."""

    def __init__(self) -> None:
        self._sums = collections.defaultdict[str, float](float)
        self._counts = collections.Counter[str]()
        self._targets = np.zeros(len(records.ACTIONS), dtype=np.int64)
        self._correct = np.zeros_like(self._targets)

    def _add(self, name: str, scores: NDArray[np.generic]) -> None:
        self._sums[name] += float(scores.sum(dtype=np.float64))
        self._counts[name] += scores.size

    def update(
        self, pred: types.HostBatch, labels: types.HostBatch
    ) -> NDArray[np.bool_]:
        """Score one batch and return complete per-row decision matches."""
        reproduced = self.update_grounding(pred, labels)
        valid = labels["valid"] > 0
        for name in ("key", "direction", "amount", "handoff", "flags"):
            mask = valid[:, None] if name == "flags" else valid
            selected = mask & (labels[name] >= 0)
            matches = pred[name] == labels[name]
            self._add(name + "_accuracy", matches[selected])
            if name != "handoff":
                reproduced &= (
                    (matches | ~selected).reshape(len(valid), -1).all(axis=1)
                )
        routed = valid & (labels["handoff"] >= 0)
        called = pred["handoff"] == 1
        needed = labels["handoff"] == 1
        self._add("handoff_precision", needed[routed & called])
        self._add("handoff_recall", called[routed & needed])
        copy = valid & (labels["span"] >= 0).all(axis=1)
        match = (pred["span"] == labels["span"]).all(axis=1)
        self._add("span_accuracy", match[copy])
        keys = np.isin(labels["action"], records.KEY_ACTIONS)
        payload = np.isin(labels["action"], records.COPY_ACTIONS)
        possible = (~keys | (labels["key"] >= 0)) & (~payload | copy)
        reproduced &= (~payload | match) & possible
        active = valid & (labels["action"] >= 0)
        self._add("representable", possible[active])
        self._add("recorded_action", reproduced[active])
        self._add("supported_accuracy", reproduced[active & possible])
        return reproduced

    def update_grounding(
        self, pred: types.HostBatch, labels: types.HostBatch
    ) -> NDArray[np.bool_]:
        """Return operation and geometry matches, including both drag ends."""
        valid = labels["valid"] > 0
        action = labels["action"].astype(np.intp, copy=False)
        active = valid & (action >= 0)
        correct = pred["action"] == action
        np.add.at(self._targets, action[active], 1)
        np.add.at(self._correct, action[active & correct], 1)
        self._add("action_accuracy", correct[active])
        absent = pred["action"] == _ABSENT
        self._add("predicted_absent", absent[active])
        self._add("absent_precision", correct[active & absent])
        self._add("absent_recall", correct[active & (action == _ABSENT)])

        def spatial(
            name: str, hits: NDArray[np.bool_], mask: NDArray[np.bool_]
        ) -> None:
            self._add(name, hits[mask])
            self._add("action_" + name, (correct & hits)[mask])

        def close(field: str) -> NDArray[np.bool_]:
            guess = pred[field].astype(np.float32, copy=False)
            delta = guess - labels[field].astype(np.float32, copy=False)
            return np.asarray(
                np.linalg.norm(delta, axis=1) <= POINT_TOLERANCE, np.bool_
            )

        points = active & (labels["point"] >= 0).all(axis=1)
        hit = close("point")
        spatial("point_within_03", hit, points)
        drag = points & (action == _DRAG) & (labels["end"] >= 0).all(axis=1)
        end_hit = close("end") if drag.any() else np.ones_like(hit)
        spatial("drag_both_within_03", hit & end_hit, drag)
        box = labels["box"].astype(np.float32, copy=False)
        boxed = active & (box >= 0).all(axis=1)
        spatial("unboxed_within_03", hit, points & ~boxed)
        point = pred["point"]
        inside = ((point >= box[:, :2]) & (point <= box[:, 2:])).all(axis=1)
        spatial("point_in_box", np.asarray(inside, np.bool_), boxed)
        guess = pred["box"].astype(np.float32, copy=False)
        overlap = _iou(guess[boxed], box[boxed])
        self._add("box_iou", overlap)
        self._add("action_box_iou", overlap * correct[boxed])
        start_ok = np.where(boxed, inside, ~points | hit)
        spatial_ok = start_ok & (~drag | end_hit)
        joint = np.asarray(active & correct & spatial_ok, dtype=np.bool_)
        self._add("action_and_target", joint[active])
        return joint

    def result(self) -> dict[str, float | int]:
        """Return stage scores, averaging recall over observed actions."""
        present = self._targets > 0
        recalls = self._correct[present] / self._targets[present]
        scores: dict[str, float | int] = {
            "action_macro_recall": (
                float(recalls.mean()) if recalls.size else 0.0
            ),
            "action_macro_recall_support": recalls.size,
        }
        for name, count in self._counts.items():
            scores[name] = self._sums[name] / count if count else 0.0
            scores[name + "_support"] = count
        return scores
