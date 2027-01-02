"""Visible decision context and masked targets for the four SkyCUA phases."""

from collections.abc import Mapping
import dataclasses
import re
import string

from minifield_training.core import json_io

STAGES = ("grounding", "action", "handoff", "collaboration")
ACTIONS = (
    "click",
    "double_click",
    "right_click",
    "long_press",
    "hover",
    "drag",
    "scroll",
    "type",
    "key",
    "hotkey",
    "navigate_back",
    "navigate_home",
    "open_app",
    "wait",
    "done",
    "fail",
    "triple_click",
    "absent",
)
DIRECTIONS = ("up", "down", "left", "right")
AMOUNTS = tuple(range(1, 9))
FLAGS = ("clear", "select", "enter")
_SINGLE = (
    "Enter Tab Escape Backspace Delete Meta Space ArrowUp ArrowDown ArrowLeft"
    " ArrowRight Home End PageUp PageDown"
)
_COMBOS = (
    "Control+Shift+t Control+Shift+s Alt+Tab Alt+F4 Control+Enter Shift+Tab"
    " Meta+c Meta+v Meta+a"
)
KEYS = (
    *_SINGLE.split(),
    *string.ascii_lowercase,
    *string.digits,
    *(f"F{i}" for i in range(1, 13)),
    *(f"Control+{letter}" for letter in string.ascii_lowercase),
    *_COMBOS.split(),
)
_POINTER = frozenset(ACTIONS[:6]) | {"triple_click"}
_PAYLOAD = {"type": "text", "open_app": "name"}
_KEY_KINDS = ("key", "hotkey")
COPY_ACTIONS = tuple(ACTIONS.index(kind) for kind in _PAYLOAD)
KEY_ACTIONS = tuple(ACTIONS.index(kind) for kind in _KEY_KINDS)
_FEEDBACK = ("[page_changed]", "[screen_unchanged]", "[action_error]")


@dataclasses.dataclass(frozen=True, slots=True)
class Record:
    """Only image, dimensions and prompt belong in the model input."""

    image: str
    width: int
    height: int
    prompt: str
    action: int
    point: tuple[float, float] | None
    end: tuple[float, float] | None
    box: tuple[float, float, float, float] | None
    key: int
    direction: int
    amount: int
    text: str | None
    flags: tuple[int, int, int]
    handoff: int
    has_plan: bool = False
    copy_ranges: tuple[tuple[int, int], ...] = ()


class InvalidFrame(ValueError):
    """The current screenshot reference or its dimensions are invalid."""


def _frame(row: Mapping[str, object]) -> tuple[str, int, int]:
    image = row.get("image_sha256")
    size = row.get("image_size")
    paths = row.get("image_paths")
    if (
        not isinstance(image, str)
        or not re.fullmatch("[0-9a-f]{64}", image)
        or row.get("image_path") != "media://" + image
        or not isinstance(paths, list)
        or not paths
        or paths[-1] != row["image_path"]
        or not isinstance(size, list)
        or len(size) != 2
        or not all(
            isinstance(n, int) and not isinstance(n, bool) and n > 0
            for n in size
        )
    ):
        raise InvalidFrame("Invalid current screenshot reference or dimensions")
    return image, size[0], size[1]


def _coordinate(value: object, limit: int) -> float:
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not 0 <= value <= limit
    ):
        raise ValueError("Invalid coordinate")
    return value / limit


def _box(value: object) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("Expected four box edges")
    left, top, right, bottom = (_coordinate(v, 1) for v in value)
    if left >= right or top >= bottom:
        raise ValueError("Empty or inverted box")
    return left, top, right, bottom


def _point(
    action: Mapping[str, object], suffix: str = ""
) -> tuple[float, float] | None:
    x, y = action.get("x" + suffix), action.get("y" + suffix)
    if x is None and y is None:
        return None
    return _coordinate(x, 999), _coordinate(y, 999)


def _plan(row: Mapping[str, object], events: list[dict[str, object]]) -> str:
    """Keep the previous planner's instructions, discarding its rationale."""
    selected = row.get("handoff_index")
    for i in reversed(range(len(events))):
        if selected is not None and i != selected:
            continue
        event = events[i]
        if event.get("accepted_route") != "native":
            continue
        raw = event.get("native_response_optional")
        if not isinstance(raw, str) or raw.count("</think>") != 1:
            continue
        body = raw.partition("</think>")[0].strip().removeprefix("<think>")
        body = body.strip()
        if "<" in body:
            return ""
        if selected == i and row.get("plan_origin") in ("template", "azure"):
            return body[:320] if "\n" not in body else ""
        marker = re.search(r"(?im)^plan:\s*", body)
        if marker:
            body = body[marker.end() :]
        elif row.get("plan_handoff_stream") not in (
            "v3_replan",
            "v3_recover",
            "v3_continue",
            "v3_complete",
            "v3_incomplete",
        ):
            return ""
        steps = re.findall(r"(?m)^\s*\d+[.)]\s+(.+)$", body)
        if steps:
            return " / ".join(steps)[:320]
        break
    return ""


def _previous(event: Mapping[str, object]) -> str:
    """Keep executed operations, omitting typed content and model responses."""
    action = event.get("canonical_action")
    if not isinstance(action, dict) or action.get("kind") not in ACTIONS:
        return ""
    summary = str(action["kind"])
    for field in ("key", "combo", "direction"):
        value = action.get(field)
        if isinstance(value, str) and (value in KEYS or value in DIRECTIONS):
            summary += " " + value
    for field in ("x", "y", "x2", "y2"):
        coord = action.get(field)
        if isinstance(coord, float | int) and 0 <= coord <= 999:
            summary += f" {round(coord)}"
    return summary


def _context(
    row: Mapping[str, object], grounding: bool, plans: bool, orientation: str
) -> tuple[str, str, str]:
    task, platform = row.get("instruction"), row.get("platform")
    history = row.get("history", [])
    if (
        not isinstance(task, str)
        or not task.strip()
        or platform not in ("desktop", "mobile", "web")
        or not isinstance(history, list)
    ):
        raise ValueError("Invalid task, platform or history")
    mode = "Find" if grounding else "Act"
    lines = [f"{mode} ({platform}, {orientation}): {task}"]
    events = [json_io.object_map(item) for item in history]
    previous = list(filter(None, map(_previous, events[-3:])))
    if previous:
        lines.append("Previous: " + " / ".join(previous))
    if events and events[-1].get("execution_feedback") in _FEEDBACK:
        lines.append(str(events[-1]["execution_feedback"]))
    plan = _plan(row, events) if plans else ""
    if plan:
        lines.append("Plan: " + plan)
    return "\n".join(lines), task, plan


def _key(kind: str, action: Mapping[str, object]) -> int:
    value = action.get("combo" if kind == "hotkey" else "key")
    if (
        kind in _KEY_KINDS
        and isinstance(value, str)
        and value in KEYS
        and ("+" in value) == (kind == "hotkey")
    ):
        return KEYS.index(value)
    return -1


def _flag(value: object) -> int:
    if value is None:
        return -1
    if not isinstance(value, bool):
        raise ValueError("Invalid type flag")
    return int(value)


def parse(stage: str, row: Mapping[str, object]) -> Record:
    """Read a pinned SkyCUA row without disclosing labels to the prompt."""
    grounding = row.get("grounding")
    if (
        stage not in STAGES
        or not isinstance(grounding, bool)
        or (stage == "grounding" and not grounding)
        or row.get("coordinate_space", "unified_0_999") != "unified_0_999"
    ):
        raise ValueError("Unexpected stage or coordinate space")
    image, width, height = _frame(row)
    orientation = "portrait" if width < height else "landscape"
    prompt, task, plan = _context(
        row, grounding, stage in ("handoff", "collaboration"), orientation
    )
    action = json_io.object_map(row.get("action"))
    kind = action.get("kind")
    if not isinstance(kind, str) or kind not in ACTIONS[:-1]:
        raise ValueError("Unknown SkyCUA operation")
    if grounding and kind == "done":
        kind = "absent"
    point, end = _point(action), _point(action, "2")
    if (
        (kind in _POINTER and point is None)
        or (kind not in _POINTER | {"scroll", "type"} and point is not None)
        or (kind == "drag") != (end is not None)
    ):
        raise ValueError("Unexpected spatial target")
    box = _box(row.get("bbox_norm"))
    if box is not None and point is None:
        raise ValueError("Unexpected box without a pointer")
    key = _key(kind, action)
    direction = amount = -1
    if kind == "scroll":
        value = action.get("direction")
        if not isinstance(value, str) or value not in DIRECTIONS:
            raise ValueError("Invalid scroll direction")
        direction = DIRECTIONS.index(value)
        count = action.get("amount")
        if count is not None:
            if (
                not isinstance(count, int)
                or isinstance(count, bool)
                or count not in AMOUNTS
            ):
                raise ValueError("Invalid scroll amount")
            amount = AMOUNTS.index(count)
    flags = (-1, -1, -1)
    if kind == "type":
        clear, select, enter = (_flag(action.get(field)) for field in FLAGS)
        flags = (clear, select, enter)
    text = None
    ranges: tuple[tuple[int, int], ...] = ()
    if kind in _PAYLOAD:
        start = prompt.index(": ") + 2
        ranges = ((start, start + len(task)),)
        if plan:
            ranges += ((len(prompt) - len(plan), len(prompt)),)
        payload = action.get(_PAYLOAD[kind])
        if (
            isinstance(payload, str)
            and payload
            and (payload in task or payload in plan)
        ):
            text = payload
    handoff = int(
        kind in ("absent", "fail")
        or (kind in _KEY_KINDS and key < 0)
        or (kind in _PAYLOAD and text is None)
    )
    return Record(
        image,
        width,
        height,
        prompt,
        ACTIONS.index(kind),
        point,
        end,
        box,
        key,
        direction,
        amount,
        text,
        flags,
        handoff,
        has_plan=bool(plan),
        copy_ranges=ranges,
    )
