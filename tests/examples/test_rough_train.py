"""The continuation plan includes pairs still arriving during training."""

import json
from pathlib import Path

import numpy as np

from examples.turn_detection import rough_train


def test_stream_plan(tmp_path: Path) -> None:
    """Use all labels for weights, but schedule ready pairs first."""
    labels = tmp_path / "teacher-labels"
    raw = tmp_path / "raw/train"
    raw.mkdir(parents=True)
    (labels / "train").mkdir(parents=True)
    manifest = {}
    for name in ("b", "b--1", "a", "a--1"):
        key = f"train/{name}.npz"
        manifest[key] = "unused"
        scores = np.zeros((33, 8), np.float32)
        scores[:, int(name == "a")] = 1
        np.savez(labels / key, logits=scores)
        if name != "a--1":
            (raw / f"{name}.npz").touch()
    (labels / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    sizes, balance = rough_train.inventory(tmp_path)
    assert sum(sizes.values()) == 8
    assert balance[:2] == (1.0, 3**0.5)
    assert rough_train.order(tmp_path, sizes) == [
        "b.npz",
        "b--1.npz",
        "a.npz",
        "a--1.npz",
    ]
