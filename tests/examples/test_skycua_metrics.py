"""Check stage-wide denominators, spatial boundaries and argument masks."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from examples.skycua import choices
from examples.skycua import metrics
from examples.skycua import records
from minifield_training.core import json_io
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


def test_ranked_clicks() -> None:
    """Include wrong operations, preserve boundary ties and omit padding."""
    guess = _labels("click", "click", "click", "click", "wait", "click")
    actual = _labels("click", "wait", "click", "click", "wait", "click")
    guess["action_probability"] = np.array([0.6, 1, 0.8, 0.8, 1, 1], np.float32)
    guess["patch_probability"] = np.array(
        [0.9, 0.2, 0.8, 0.4, 1, 1], np.float32
    )
    guess["key_confidence"] = np.zeros(6, np.float32)
    guess["slot"] = np.zeros((6, 1), np.float32)
    guess["operation_logits"] = np.zeros((6, len(records.ACTIONS)), np.float32)
    actual["valid"][-1] = False
    seen = np.ones(6, bool)
    complete = np.array([False, False, True, True, True, True])
    captured = choices.Capture(jnp.ones((len(records.ACTIONS), 1)))
    captured.add(guess, actual, seen, complete)
    scores = captured.ranked_clicks((1, 2, 6))
    assert scores["tasks"] == 5
    assert scores["all"] == {"calls": 4, "operations": 3, "complete": 2}
    op = json_io.object_map(scores["operation"])
    patch = json_io.object_map(scores["patch"])
    joint = json_io.object_map(scores["product"])
    assert op["2"] == {"calls": 1, "operations": 0, "complete": 0}
    assert patch["1"] == {"calls": 1, "operations": 1, "complete": 0}
    assert joint["1"] == {"calls": 1, "operations": 1, "complete": 1}
    assert joint["2"] == {"calls": 2, "operations": 2, "complete": 1}
    assert joint["6"] == scores["all"]
    only_wait = choices.Capture(captured.head)
    only_wait.add(guess, actual, guess["action"] != 0, complete)
    assert only_wait.ranked_clicks()["all"] == {
        "calls": 0,
        "operations": 0,
        "complete": 0,
    }


def test_click_probe() -> None:
    """A label change only recovers a task if the other fields match."""
    logits = np.full((4, len(records.ACTIONS)), -1, np.float32)
    logits[:, records.ACTIONS.index("click")] = [0.1, 0.2, 0.05, 0.3]
    logits[:, records.ACTIONS.index("right_click")] = 0
    gold = _labels("right_click", "click", "right_click", "click")
    other = np.array([True, True, False, True])
    actual = np.asarray(gold["action"], np.int32)
    assert choices.click_probe(logits, actual, other) == {
        "flips": 3,
        "calls": 1,
        "operations": 3,
        "gained": 1,
        "lost": 1,
        "complete": 2,
    }
    assert np.all(logits.argmax(axis=1) == records.ACTIONS.index("click"))


def test_operation_swap() -> None:
    """Check tied ranks and separate operation hits from target hits."""
    gold = _labels(
        "right_click", "click", "right_click", "click", "right_click"
    )
    gold["valid"][-1] = False
    gold["point"][:] = 0.5
    tasks = np.array([True, True, True, False, True])
    logits = np.full((len(records.ACTIONS), 2), -0.25, np.float32)
    logits[0] = [1, 2]
    logits[2] = [2, 1]

    def capture(reverse: bool) -> choices.Capture:
        weights = jnp.asarray(logits[:, ::-1] if reverse else logits)
        data = choices.Capture(weights)
        guess = _labels("right_click", "click", "click", "click", "right_click")
        guess["point"][:] = 0.5
        guess["point"][0] = 0.9
        guess["key_confidence"] = np.ones(5, np.float32)
        guess["action_probability"] = np.ones(5, np.float32)
        guess["patch_probability"] = np.ones(5, np.float32)
        guess["slot"] = np.array(
            [[1, 0], [0, 1], [0, 1], [1, 0], [0, 1]], np.float32
        )
        guess["operation_logits"] = guess["slot"] @ np.asarray(weights).T
        if reverse:
            guess["action"][:3] = [0, 2, 2]
        data.add(
            guess,
            gold,
            tasks,
            np.array([False, not reverse, reverse, False, False]),
        )
        return data

    original, updated = capture(False), capture(True)
    result = choices.compare(original, updated)
    assert result["parent"] == result["updated_with_parent_head"]
    assert result["updated"] == result["parent_with_updated_head"]
    parent = json_io.object_map(result["parent"])
    assert (parent["rows"], parent["operations"], parent["complete"]) == (
        3,
        2,
        1,
    )
    classes = json_io.object_map(parent["classes"])
    right = json_io.object_map(classes["right_click"])
    for field in ("average_precision", "raw_ap", "equal_norm_ap"):
        assert right[field] == pytest.approx(5 / 6)
    assert right["predictions"] == {"click": 1, "right_click": 1}
    assert (right["top_two"], right["locations"], right["complete"]) == (
        2,
        1,
        0,
    )
    assert json_io.object_map(classes["click"])["false_positives"] == 1
    drift = capture(False)
    drift.slots[0][0] = [0.49, 0.51]
    measured = drift.score(drift.head)
    assert measured["reprojection_flips"] == 1
    assert measured["operations"] == 2
    assert measured["complete"] == 1
    assert drift.score(updated.head)["operations"] == 2
    original.checks[0][1, 0] = 0
    with pytest.raises(ValueError, match="replay"):
        choices.compare(original, updated)


def test_cell_reach() -> None:
    """Bound offset and reranking gains on a rectangular patch grid."""
    labels = _labels(
        "click", "click", "click", "right_click", "click", "click", "click"
    )
    labels["valid"][-1] = False
    labels["point"][:] = [
        (0.03, 0.12),
        (0.15, 0.2),
        (0.2, 0.1),
        (0.83, 0.12),
        (0.21, 0.1),
        (0.34, 0.5),
        (0.03, 0.12),
    ]
    labels["box"][4] = [0.20, 0.05, 0.25, 0.14]
    labels["box"][5] = [0.085, 0.08, 0.5, 0.8]
    outputs: types.HostBatch = {
        "grid": np.array([8, 4], np.int32),
        "patches": np.tile(np.array([0, 1, 8, 4, 6], np.int32), (7, 1)),
        "point": np.tile(np.array([0.03, 0.12], np.float32), (7, 1)),
    }
    capture = choices.Capture(jnp.ones((len(records.ACTIONS), 2)))
    capture.locate("action", outputs, labels, np.ones(7, np.bool_))
    assert capture.targets["action/point"] == {
        "rows": 4,
        "hit": 1,
        "offset": 1,
        "adjacent": 1,
        "far": 1,
        "far_top_five": 1,
    }
    assert capture.targets["action/small"]["adjacent"] == 1
    assert capture.targets["action/large"]["offset"] == 1
    assert capture.targets["action/right_click"]["far_top_five"] == 1


def test_retrieval() -> None:
    """A budget cannot split a tie between keyboard hits and other tasks."""
    key, shortcut = records.KEY_ACTIONS
    click = records.ACTIONS.index("click")
    labels = np.array([key, shortcut, key] + [click] * 1915, np.int32)
    other = np.ones(len(labels), np.bool_)
    other[1] = False
    scores = np.full((len(labels), len(records.ACTIONS)), 1e-8, np.float32)
    scores[:3, [key, shortcut]] = [[0.4, 0.4], [0.4, 0.4], [0.1, 0.2]]
    scores[3:12, key] = 0.95
    scores[12:23, [key, shortcut]] = [0.4, 0.4]
    scores[23:41, key] = 0.6
    scores[:, click] = 1.0 - scores.sum(axis=1)
    logp = np.log(scores)
    found = choices.retrieval(logp, labels, other)
    assert set(found) == {"9", "19", "27", "38"}
    assert (
        found["9"]
        == found["19"]
        == {
            "false_positives": 9,
            "key": 0,
            "key_payload": 0,
            "hotkey": 0,
            "hotkey_payload": 0,
        }
    )
    assert found["27"] == {
        "false_positives": 20,
        "key": 1,
        "key_payload": 1,
        "hotkey": 1,
        "hotkey_payload": 0,
    }
    assert found["38"] == dict(
        found["27"], false_positives=38, key=2, key_payload=2
    )
    assert found == choices.retrieval(logp[::-1], labels[::-1], other[::-1])
    assert choices.retrieval(logp[:3], labels[:3], other[:3])["0"] == dict(
        found["38"], false_positives=0
    )


def test_keyboard_group() -> None:
    """Separate a subtype fix from a recovered shortcut and a lost click."""
    keys = np.array(records.KEY_ACTIONS)
    chances = np.full((4, len(records.ACTIONS)), 1e-8, np.float32)
    chances[:, 0] = [0.4, 0.1, 0.45, 0.9]
    chances[:, keys] = [[0.3, 0.3], [0.8, 0.1], [0.36, 0.19], [0.05, 0.05]]
    result = choices.keyboard(
        np.log(chances),
        np.array([keys[1], keys[1], 0, 0], np.int32),
        np.array([True, True, True, False]),
        np.ones(4, np.float32),
    )
    assert result["operation_ap"] == 1
    assert result["payload_confidence_ap"] == 0.5
    assert result["complete"] == 0
    assert result["selected_complete"] == 1
    assert result["merged_complete"] == 2
    assert (result["false_positives"], result["merged_false_positives"]) == (
        0,
        1,
    )
    assert result["merged_all"] == 2
