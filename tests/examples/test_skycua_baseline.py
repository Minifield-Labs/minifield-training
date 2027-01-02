"""Grounding score compatibility with the native box API."""

from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from PIL import Image
import pytest

from examples.skycua import baseline
from examples.skycua import metrics
from examples.skycua import records
from examples.skycua import screenspot
from examples.skycua import stage
from minifield_training.artifacts import files


def test_instruction_preserves_content() -> None:
    """Strip only the first delimiter when comparing the released API."""
    task = "Locate Label: main title\non page 4"
    prompt = "Find (web, landscape): " + task
    assert baseline.instruction(prompt, False) == prompt
    assert baseline.instruction(prompt, True) == task
    with pytest.raises(ValueError):
        baseline.instruction(task, True)


def test_original_at_matched_size(tmp_path: Path) -> None:
    """Send only the screenshot and instruction, preserving portrait layout."""
    key = "a" * 64
    item = screenspot.admit(
        {
            "img_filename": "app.png",
            "instruction": "Choose the title",
            "bbox": [10, 20, 40, 60],
            "data_type": "text",
        },
        "web",
        key,
        (64, 128),
    )
    overlap = {
        "data": stage.DATA_REVISION,
        "revision": screenspot.REVISION,
        "frames": {
            key: {
                "same_pixels": False,
                "same_bytes": False,
                "thumbnail_rmse": 10,
            }
        },
    }
    model = mock.Mock()
    model.system_one_batch.return_value = [
        {
            "answers": {
                "target": {
                    "type": "box",
                    "found": 0.9,
                    "box": {
                        "left": 0.3,
                        "top": 0.2,
                        "right": 0.5,
                        "bottom": 0.6,
                    },
                }
            }
        }
    ] * 2
    with (
        mock.patch.object(files, "read_json", return_value=overlap),
        mock.patch.object(screenspot, "open_archive"),
        mock.patch.object(screenspot, "questions", return_value=[item]),
        mock.patch.object(
            screenspot, "load_image", return_value=Image.new("RGB", (64, 128))
        ),
    ):
        report = baseline.screen_reference(model, tmp_path, (768, 512), 2, True)
    assert report["scores"]["all"] == [1, 1]
    assert report["screens"]["hits"] == [1]
    request = model.system_one_batch.call_args.args[0][0]
    assert request[1] == {
        "target": {"type": "box", "instructions": "Choose the title"}
    }
    assert request[2][0].size == (512, 768)


def test_reference_needs_whole_patches(tmp_path: Path) -> None:
    """Reject misaligned frames before reading the benchmark or running D1."""
    with pytest.raises(ValueError, match="aligned"):
        baseline.screen_reference(None, tmp_path, (1151, 768), 4, True)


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
