"""Grounding score compatibility with the native box API."""

from typing import Any

import numpy as np
import pytest

from examples.skycua import baseline
from examples.skycua import metrics
from examples.skycua import records


def test_instruction_preserves_content() -> None:
    """Strip only the first delimiter when comparing the released API."""
    task = "Locate Label: main title\non page 4"
    prompt = "Find (web, landscape): " + task
    assert baseline.instruction(prompt, False) == prompt
    assert baseline.instruction(prompt, True) == task
    with pytest.raises(ValueError):
        baseline.instruction(task, True)


def test_box_presence_and_joint_accuracy() -> None:
    """Abstentions on visible controls count as missed targets."""
    box = {"left": 0.5, "top": 0.25, "right": 1.0, "bottom": 0.75}

    def reply(found: float, value: dict[str, float] | None) -> dict[str, Any]:
        return {
            "answers": {"target": {"type": "box", "found": found, "box": value}}
        }

    present, absent = reply(0.5, box), reply(0.49, None)
    pred = baseline.decode([present, absent, absent])
    np.testing.assert_array_equal(pred["point"][0], [0.75, 0.5])
    labels = baseline.decode([present, present, absent])
    labels["valid"] = np.ones(3, dtype=np.bool_)
    labels["end"] = np.full((3, 2), -1, np.float32)
    report = metrics.Report()
    report.update_grounding(pred, labels)
    scores = report.result()
    assert scores["action_point_in_box"] == scores["action_box_iou"] == 0.5
    assert scores["action_and_target"] == 2 / 3
    assert scores["predicted_absent"] == 2 / 3
    assert scores["absent_precision"] == 0.5
    assert scores["absent_recall"] == 1.0
    assert "handoff_accuracy" not in scores
    assert pred["action"][1] == records.ACTIONS.index("absent")
    for bad in (
        reply(0.49, box),
        reply(0.5, None),
        reply(1, dict(box, left=1)),
    ):
        with pytest.raises(ValueError):
            baseline.decode([bad])
