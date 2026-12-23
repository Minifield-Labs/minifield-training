"""CPU fixture for checkpoint continuation and turn-adapter export."""

import dataclasses
import json
from pathlib import Path

import jax
import numpy as np

from examples.turn_detection import train


def test_resume_and_export(tmp_path: Path) -> None:
    """Two committed updates across calls, full reload and scored test rows."""
    settings = train.Settings(
        rows=jax.device_count(),
        rank=2,
        steps=3,
        context=1,
        epochs=1,
        smoke=True,
    )
    run = train.prepare(settings, tmp_path, "cpu")
    assert train.train(run, max_steps=1) is None
    assert not run.evaluator.directory.exists()
    first, cursor = run.restore(tmp_path / "checkpoints" / "step-00000001")
    assert cursor.next_batch == int(first["step"]) == 1
    assert any(
        np.any(np.asarray(value))
        for key, value in first["params"].items()
        if key.endswith(".lora_B")
    )
    assert train.train(run) == tmp_path / "adapter"
    final, cursor = run.restore(tmp_path / "checkpoints" / "step-00000002")
    assert cursor.next_batch == int(final["step"]) == 2
    result = json.loads(
        (tmp_path / "adapter" / "config.json").read_text(encoding="utf-8")
    )
    assert result["step"] == 2
    with np.load(tmp_path / "evaluations" / "adapted-test.npz") as data:
        np.testing.assert_array_equal(data["sessions"], ["test"])
        np.testing.assert_array_equal(data["offsets"], [0, 7])
        assert data["student_logits"].shape == (7, 8)
        assert np.isfinite(data["student_logits"]).all()
    continuous = dataclasses.replace(
        run,
        output=tmp_path / "continuous",
        evaluator=dataclasses.replace(
            run.evaluator, directory=tmp_path / "continuous" / "evaluations"
        ),
    )
    continuous.output.mkdir()
    train.train(continuous)
    exact, _ = continuous.restore(
        continuous.output / "checkpoints" / "step-00000002"
    )
    for group in ("params", "m", "v"):
        for key, value in final[group].items():
            np.testing.assert_array_equal(value, exact[group][key])
