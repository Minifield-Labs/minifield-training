"""Check SkyCUA observation boundaries and direct execution labels."""

import pytest

from examples.skycua import records

_DIGEST = "b" * 64


def _row(kind: str, **fields: object) -> dict[str, object]:
    return {
        "instruction": "Show the documents",
        "platform": "desktop",
        "image_paths": ["media://" + _DIGEST],
        "image_path": "media://" + _DIGEST,
        "image_sha256": _DIGEST,
        "image_size": [1600, 900],
        "grounding": False,
        "history": [],
        "action": {"kind": kind, **fields},
    }


def test_grounding_during_replay() -> None:
    """The row determines target visibility even during later phases."""
    row = _row("done")
    done = records.parse("action", row)
    assert records.ACTIONS[done.action] == "done" and done.handoff == 0
    row["grounding"] = True
    missing = records.parse("action", row)
    assert records.ACTIONS[missing.action] == "absent"
    assert missing.handoff == 1
    assert missing.point is None and missing.box is None
    row["action"] = {"kind": "click", "x": 333, "y": 499.5}
    point = records.parse("grounding", row)
    assert point.image == _DIGEST and (point.width, point.height) == (1600, 900)
    assert point.point == (1 / 3, 0.5) and point.box is None
    row["bbox_norm"] = [0.25, 0.33, 0.45, 0.6]
    target = records.parse("grounding", row)
    assert target.box == (0.25, 0.33, 0.45, 0.6)
    assert missing.prompt == point.prompt == target.prompt


def test_past_plan_only() -> None:
    """Expose a prior plan without the current response or private labels."""
    row = _row("type", text="April", clear=True, enter=False, select=True)
    row.update(
        history=[
            {
                "accepted_route": "native",
                "canonical_action": {"kind": "click", "x": 12, "y": 21},
                "native_response_optional": (
                    "<think>Private rationale\nPlan:\n1. Choose April\n"
                    "2. Check the list\n</think>Private call"
                ),
            },
            {
                "accepted_route": "fast",
                "native_response_optional": "<think>Private</think>",
                "canonical_action": {"kind": "type", "text": "Private"},
                "execution_feedback": "[screen_unchanged]",
            },
        ],
        native_response="Private current response",
        api_teacher_response="Private teacher",
        executed_operations=[{"kind": "type", "text": "Private"}],
        recovery=True,
        trigger_reason="Private",
        student_failed_action="Private",
        handoff_index=0,
    )
    typed = records.parse("collaboration", row)
    assert typed.prompt == (
        "Act (desktop, landscape): Show the documents\n"
        "Previous: click 12 21 / type\n[screen_unchanged]\n"
        "Plan: Choose April / Check the list"
    )
    assert typed.text == "April" and typed.flags == (1, 1, 0)
    assert typed.handoff == 0
    row["action"] = {"kind": "type", "text": "Private"}
    missing = records.parse("collaboration", row)
    assert missing.prompt == typed.prompt
    assert missing.text is None and missing.handoff == 1
    row["handoff_index"] = 1
    assert "April" not in records.parse("collaboration", row).prompt


def test_action_parameters() -> None:
    """Keep optional scroll points, drag endpoints and key chords distinct."""
    drag = records.parse("action", _row("drag", x=0, y=999, x2=999, y2=0))
    assert drag.point == (0, 1) and drag.end == (1, 0)
    assert drag.key == drag.amount == drag.direction == -1
    assert drag.flags == (-1, -1, -1)
    scroll = records.parse("action", _row("scroll", direction="left", amount=7))
    assert (
        scroll.point is None and records.DIRECTIONS[scroll.direction] == "left"
    )
    assert scroll.amount == 6
    key = records.parse("action", _row("hotkey", combo="Control+s"))
    assert records.KEYS[key.key] == "Control+s" and key.handoff == 0
    unknown = records.parse("action", _row("key", key="Control+s"))
    assert unknown.key == -1 and unknown.handoff == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"image_paths": ["media://" + "a" * 64]},
        {"image_size": [1200, False]},
        {"coordinate_space": "pixels"},
        {"action": {"kind": "click", "x": 0, "y": 1000}},
        {"action": {"kind": "drag", "x": 0, "y": 0}},
        {"action": {"kind": "scroll", "direction": "up", "amount": False}},
        {"action": {"kind": "unsupported"}},
        {"bbox_norm": [0, 0.5, 0.5, 0.3]},
        {"bbox_norm": [0, 0, 1, float("nan")]},
    ],
)
def test_invalid_target(changes: dict[str, object]) -> None:
    """Reject invalid geometry, vocabulary and screenshot identity."""
    with pytest.raises(ValueError):
        records.parse("action", _row("click", x=10, y=20) | changes)
