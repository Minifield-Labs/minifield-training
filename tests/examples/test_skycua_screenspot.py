"""Check the external frame convention and duplicate screen test."""

from typing import Any

import numpy as np
import pytest

from examples.skycua import external
from examples.skycua import overlap
from examples.skycua import records
from examples.skycua import screenspot


def test_native_boxes() -> None:
    """Use native pixels and keep the expected box outside the prompt."""
    row: dict[str, Any] = {
        "img_filename": "demo.png",
        "instruction": "Select Print",
        "bbox": [10, 20, 30, 60],
        "data_type": "icon",
    }
    item = screenspot.admit(row, "mobile", "0" * 64, (100, 200))
    assert item.record.prompt == "Find (mobile, portrait): Select Print"
    assert item.record.box == (0.1, 0.1, 0.4, 0.4)
    assert (
        screenspot.admit(
            dict(row, bbox_format="xyxy", bbox=[10, 20, 40, 80]),
            "mobile",
            "0" * 64,
            (100, 200),
        )
        == item
    )
    edge = screenspot.admit(row, "desktop", "0" * 64, (20, 40))
    assert edge.clipped and edge.record.box == (0.5, 0.5, 1, 1)
    click = records.ACTIONS.index("click")
    assert external.outcome(edge, click, 1, 1) == "hit"
    assert external.outcome(edge, click, 1.01, 1) == "edge"
    with pytest.raises(ValueError, match="outside"):
        screenspot.admit(row, "desktop", "0" * 64, (20, 20))


def test_evaluate_visible_control() -> None:
    """Count inclusive hits and refusals on every duplicate tier."""
    task = screenspot.admit(
        {
            "img_filename": "t.png",
            "instruction": "Go",
            "bbox": [10, 20, 20, 40],
            "data_type": "text",
        },
        "web",
        "1" * 64,
        (100, 100),
    )
    click = records.ACTIONS.index("click")
    assert external.outcome(task, click, 0.3, 0.2) == "hit"
    assert external.outcome(task, click, 0.31, 0.2) == "edge"
    assert external.outcome(task, click, 0.35, 0.2) == "near"
    assert external.outcome(task, click, 0.38, 0.12) == "far"
    absent = records.ACTIONS.index("absent")
    assert external.outcome(task, absent, 0.2, 0.3) == "other"
    frame = {"same_pixels": False, "same_bytes": False, "thumbnail_rmse": 5}
    assert external.groups(task, frame) == [
        "all",
        "web",
        "text",
        "web/text",
        "no_exact",
    ]
    assert "no_exact" not in external.groups(
        task, dict(frame, same_pixels=True)
    )
    assert "distinct" in external.groups(task, dict(frame, thumbnail_rmse=6))


def test_nearest_screen() -> None:
    """Separate a changed thumbnail from an exact pixel match."""
    query = np.array([[3, 4], [2, 3], [7, 7]], np.float32)
    candidates = np.array([[0, 0], [7, 7]], np.float32)
    np.testing.assert_allclose(
        overlap.nearest(query, candidates), [np.sqrt(12.5), np.sqrt(6.5), 0]
    )
    first = np.zeros((32, 32, 3), np.uint8)
    first[0, 0, 0] = 255
    other = np.roll(first, 1, axis=1)
    a, x = overlap.signature(first)
    b, y = overlap.signature(other)
    assert a != b
    np.testing.assert_array_equal(x, y)
