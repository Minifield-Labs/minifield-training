"""Measure only visible plan effects with fixed screenshots and actions."""

import json
from pathlib import Path
from unittest import mock

import numpy as np
from tokenizers import Tokenizer  # type: ignore[import-untyped]
from tokenizers import models
from tokenizers import pre_tokenizers

from examples.skycua import learn
from examples.skycua import plans
from minifield_training.kernels import types


def test_paired_plans(tmp_path: Path) -> None:
    """Hold the task and plan length fixed when changing the supplied plan."""
    folder = tmp_path / "collaboration"
    folder.mkdir()
    with (folder / "validation.jsonl").open("w") as target:
        for i in range(100):
            image = f"{i:064x}"
            plan = f"Go {i}" if i < 99 else f"Go to item {i}"
            row = {
                "image_sha256": image,
                "image_path": "media://" + image,
                "image_paths": ["media://" + image],
                "image_size": [1600, 900],
                "platform": "desktop",
                "instruction": "Read the header\nPlan: old",
                "grounding": False,
                "action": {"kind": "click", "x": 0, "y": 0},
                "history": [
                    {
                        "accepted_route": "native",
                        "native_response_optional": (
                            f"<think>Plan:\n1. {plan}</think>"
                        ),
                    }
                ],
            }
            print(json.dumps(row), file=target)

    engine = mock.Mock()
    engine.learner.recipe = learn.Recipe()
    engine.tokenizer = Tokenizer(
        models.WordLevel(
            {"?": 0, **{str(i): i + 1 for i in range(100)}}, unk_token="?"
        )
    )
    engine.tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    engine.encoder.return_value = {"images": None, "grid": None}

    def guess(
        params: object, base: object, inputs: types.DeviceBatch
    ) -> types.HostBatch:
        del params, base
        assert set(inputs) == {"images", "grid", "ids", "lengths"}
        final = np.asarray(inputs["ids"])[
            np.arange(8), np.asarray(inputs["lengths"]) - 1
        ]
        return {
            "action": (final == 0).astype(np.int32),
            "point": np.zeros((8, 2), np.float32),
            "end": np.zeros((8, 2), np.float32),
            "box": np.zeros((8, 4), np.float32),
        }

    engine.learner.predict.side_effect = guess
    with mock.patch("examples.skycua.images.Images") as factory:
        factory.return_value.__enter__.return_value.load.return_value = (
            np.zeros((8, 4, 3), np.uint8)
        )
        report = plans.evaluate(tmp_path, engine)
    assert report["truncated"] == 0
    effect = report["effects"]
    assert isinstance(effect, dict)
    assert effect["removed_joint"]["queries"] == 100
    assert effect["removed_joint"]["delta"] == 1.0
    assert effect["removed_target"]["delta"] == 0
    assert effect["swapped_joint"]["queries"] == 99
    assert effect["swapped_operation"]["delta"] == 0
