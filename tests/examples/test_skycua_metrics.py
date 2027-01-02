"""Check stage-wide denominators, spatial boundaries and argument masks."""

import json

import numpy as np
import pytest

from examples.skycua import metrics
from examples.skycua import records
from minifield_training.kernels import types


def _labels(*actions: str) -> types.HostBatch:
    count = len(actions)
    return {
        "valid": np.ones(count, np.bool_),
        "action": np.asarray(
            [records.ACTIONS.index(a) for a in actions], np.int32
        ),
        "handoff": np.zeros(count, np.int32),
        "key": np.full(count, -1, np.int32),
        "amount": np.full(count, -1, np.int32),
        "direction": np.full(count, -1, np.int32),
        "flags": np.full((count, 3), -1, np.int32),
        "span": np.full((count, 2), -1, np.int32),
        "point": np.full((count, 2), -1, np.float32),
        "end": np.full((count, 2), -1, np.float32),
        "box": np.full((count, 4), -1, np.float32),
    }


def test_stage_counts() -> None:
    """Pool unequal batch sizes and average recall over gold classes."""
    report = metrics.Report()
    first = _labels("click", "click", "click", "absent")
    first["valid"][-1] = False
    first["handoff"][0] = 1
    guesses = _labels("click", "click", "absent", "absent")
    guesses["handoff"][:] = 1
    report.update(guesses, first)
    second = _labels("absent", "wait")
    second["handoff"][1] = 1
    report.update(_labels("absent", "click"), second)
    scores = report.result()
    assert scores["action_accuracy_support"] == 5
    assert scores["action_accuracy"] == 3 / 5
    assert scores["action_macro_recall_support"] == 3
    assert scores["action_macro_recall"] == pytest.approx(5 / 9)
    assert scores["absent_precision"] == 0.5
    assert scores["absent_recall"] == 1
    assert scores["handoff_precision"] == 1 / 3
    assert scores["handoff_recall"] == 0.5
    assert scores["handoff_recall_support"] == 2
    assert scores["box_iou_support"] == scores["box_iou"] == 0
    json.dumps(scores, allow_nan=False)


def test_spatial_hits() -> None:
    """Score geometry and joint action hits, including both drag ends."""
    labels = _labels("drag", "drag", "drag", "click")
    labels["point"][:3] = 0
    labels["end"][:3] = 1
    labels["point"][3] = 0.5
    labels["box"][3] = (0, 0, 0.5, 0.5)
    pred = _labels("click", "drag", "drag", "drag")
    pred["point"][:] = [(0.03, 0), (0, 0), (0.02, 0.03), (0.5, 0.5)]
    pred["end"][:3] = 1
    pred["end"][1] = 0.9
    pred["box"][3] = (0.25, 0, 0.75, 0.5)
    report = metrics.Report()
    report.update(pred, labels)
    scores = report.result()
    assert scores["unboxed_within_03_support"] == 3
    assert scores["action_unboxed_within_03"] == 1 / 3
    assert scores["point_within_03"] == 0.75
    assert scores["action_point_within_03"] == 0.25
    assert scores["drag_both_within_03"] == 1 / 3
    assert scores["action_drag_both_within_03"] == 0
    assert scores["point_in_box"] == 1
    assert scores["action_point_in_box"] == 0
    assert scores["box_iou_support"] == 1
    assert scores["box_iou"] == pytest.approx(1 / 3)
    assert scores["recorded_action"] == 0.0


def test_masked_fields() -> None:
    """Score each supplied flag and require both endpoints of a text span."""
    labels = _labels("type", "type", "scroll", "key")
    labels["flags"][:2] = [(1, -1, 0), (-1, -1, 1)]
    labels["span"][:2] = [(1, 2), (3, 4)]
    labels["amount"][2] = 0
    labels["direction"][2] = 3
    labels["key"][3] = 5
    pred = _labels("type", "type", "scroll", "key")
    pred["flags"][:] = 1
    pred["span"][:2] = [(1, 2), (3, 3)]
    pred["amount"][2] = 0
    pred["key"][3] = 5
    report = metrics.Report()
    report.update(pred, labels)
    scores = report.result()
    assert scores["flags_accuracy"] == 2 / 3
    assert scores["flags_accuracy_support"] == 3
    assert scores["span_accuracy"] == 0.5
    assert scores["span_accuracy_support"] == 2
    assert scores["direction_accuracy"] == 0
    assert scores["amount_accuracy"] == scores["key_accuracy"] == 1
    assert scores["recorded_action"] == 0.25


def test_replayable_targets() -> None:
    """Use box inclusion and distinguish unrepresentable payloads."""
    labels = _labels("click", "type", "key", "fail", "absent")
    labels["point"][0] = (0.2, 0.2)
    labels["box"][0] = (0, 0, 1, 1)
    pred = _labels("click", "type", "key", "fail", "absent")
    pred["point"][0] = (0.7, 0.6)
    pred["handoff"][:] = 1
    report = metrics.Report()
    report.update(pred, labels)
    scores = report.result()
    assert scores["point_within_03"] == 0.0
    assert scores["recorded_action"] == 3 / 5
    assert scores["supported_accuracy"] == 1.0
    assert scores["supported_accuracy_support"] == 3
