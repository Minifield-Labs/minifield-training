"""Deterministic extra training windows for rare teacher states."""

import dataclasses
import math

import numpy as np

from examples.turn_detection import train_data
from examples.turn_detection import train_model

_RARE = ("third_party", "take_turn", "acknowledge", "resumed")


def select(
    windows: list[train_data.Window], fraction: float, seed: int
) -> tuple[list[train_data.Window], dict[str, object]]:
    """Balance rare-state draws and give each window at most one extra pass."""
    if not 0 < fraction <= 1:
        raise ValueError("Choose a rare fraction in (0, 1]")
    requested = math.floor(len(windows) * fraction + 0.5)
    if requested == 0:
        raise ValueError("Rare fraction rounds to zero extra windows")

    states = train_model.STATES
    buckets: dict[int, list[int]] = {states.index(s): [] for s in _RARE}
    counts = np.zeros((len(windows), len(states)), np.int64)
    for index, window in enumerate(windows):
        fresh = window.logits[window.context :].argmax(axis=-1)
        counts[index] = np.bincount(fresh, minlength=len(states))
        for code, bucket in buckets.items():
            if counts[index, code]:
                bucket.append(index)

    rng = np.random.default_rng(seed)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    order = sorted(buckets, key=lambda code: len(buckets[code]))
    selected: dict[int, str] = {}
    while len(selected) < requested:
        previous = len(selected)
        for code in order:
            bucket = buckets[code]
            while bucket and bucket[-1] in selected:
                bucket.pop()
            if bucket:
                selected[bucket.pop()] = states[code]
                if len(selected) == requested:
                    break
        if len(selected) == previous:
            break
    if not selected:
        raise ValueError("No scored training windows contain a rare state")

    copies = [
        dataclasses.replace(windows[i], id=windows[i].id + ":rare")
        for i in selected
    ]
    before = counts.sum(axis=0)
    after = before + counts[list(selected)].sum(axis=0)
    return windows + copies, {
        "format": "minifield.turn-exposure/1",
        "seed": seed,
        "fraction": fraction,
        "original_windows": len(windows),
        "requested_windows": requested,
        "extra_windows": len(selected),
        "before": dict(zip(states, before.tolist(), strict=True)),
        "after": dict(zip(states, after.tolist(), strict=True)),
        "draws": [
            {"window": windows[i].id, "state": name}
            for i, name in selected.items()
        ],
    }
