"""Count both annotation tracks without estimating playback eligibility."""

import collections
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

from minifield_training.artifacts import files

_COMPETITIVE = "Floor-taking Competitive Interruption"
_COOPERATIVE = "Floor-taking Cooperative Interruption"
TARGETS = {
    _COMPETITIVE: 3,
    _COOPERATIVE: 3,
    "Acknowledgement Backchannel": 4,
    "Continuer Backchannel": 4,
}
_RELATED = re.compile(
    r"floor|interrupt|competitive|cooperative|back[\s_-]*channel"
    r"|acknowledg|continuer",
    re.IGNORECASE,
)


def _track(read: Callable[[str], list[str]], name: str) -> list[str]:
    """Pace serial downloads and keep transport diagnostics off stdout."""
    delay = 0.7
    for attempt in range(4):
        time.sleep(delay)
        try:
            return read(name)
        except Exception as exc:
            response = getattr(exc, "response", None)
            if (
                response is not None
                and response.status_code == 429
                and attempt < 3
            ):
                retry = str(response.headers.get("Retry-After", ""))
                delay = max(1, int(retry)) if retry.isdecimal() else 300
                continue
            raise RuntimeError(
                f"Annotation request failed ({type(exc).__name__})"
            ) from None
    raise AssertionError("Exhausted annotation requests")


def _task(
    directory: Path, revision: str, item: str, read: Callable[[str], list[str]]
) -> collections.Counter[str]:
    """Publish a count file only once both speaker tracks are complete."""
    key = hashlib.sha256(item.encode()).hexdigest() + ".json"
    path = directory / key
    if path.exists():
        row = json.loads(files.contained_file(directory, key).read_bytes())
        if row["revision"] != revision or row["item"] != item:
            raise ValueError("Mismatched annotation cache")
        return collections.Counter(row["counts"])
    counts: collections.Counter[str] = collections.Counter()
    for speaker in (1, 2):
        counts.update(
            _track(read, f"{item}/speaker_{speaker}_annotation_a.srt")
        )
    files.write_json(
        path, {"item": item, "revision": revision, "counts": counts}
    )
    return counts


def _totals(counts: collections.Counter[str]) -> dict[str, int]:
    return {
        "interruptions": counts[_COMPETITIVE] + counts[_COOPERATIVE],
        "competitive": counts[_COMPETITIVE],
        "cooperative": counts[_COOPERATIVE],
        "backchannels": sum(counts[k] for k, v in TARGETS.items() if v == 4),
    }


def scan(
    root: Path,
    binding: dict[str, str],
    items: list[str],
    current: set[str],
    read: Callable[[str], list[str]],
) -> None:
    """Rank remaining tasks by exact interruption counts across both roles."""
    if (
        not current
        or not current.issubset(items)
        or len(items) != len(set(items))
        or any(len(files.relative_path(i).parts) != 1 for i in items)
    ):
        raise ValueError("Invalid annotation inventory")
    directory = root / "tasks"
    directory.mkdir(parents=True, exist_ok=True)
    groups = {"all": len(items), "current": len(current)}
    groups["remaining"] = len(items) - len(current)
    totals = {
        group: collections.Counter(dict.fromkeys(TARGETS, 0))
        for group in groups
    }
    ranking: list[dict[str, Any]] = []
    for index, item in enumerate(items, 1):
        counts = _task(directory, binding["revision"], item, read)
        totals["all"].update(counts)
        totals["current" if item in current else "remaining"].update(counts)
        task = _totals(counts)
        if item not in current and task["interruptions"]:
            ranking.append({"item": item, **task})
        if index % 25 == 0:
            print("Annotation tasks", index, "/", len(items), flush=True)
    summary: dict[str, Any] = {
        **binding,
        "format": "minifield.turn-cues/1",
        "related_labels": sorted(
            k for k in totals["all"] if k not in TARGETS and _RELATED.search(k)
        ),
        "ranking": sorted(
            ranking, key=lambda row: (-row["interruptions"], row["item"])
        ),
        **{
            k: {"tasks": groups[k], "counts": counts, **_totals(counts)}
            for k, counts in totals.items()
        },
    }
    files.write_json(root / "summary.json", summary)
