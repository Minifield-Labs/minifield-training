"""Check full training, storage integrity and exact continuation."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from examples.turn_detection import full_state
from examples.turn_detection import train_full
from minifield_training.optimizers import adafactor


def test_checked_resume_and_rejection(tmp_path: Path) -> None:
    """Resume exactly, including stochastic rounding and second moments."""

    def initial() -> adafactor.State:
        return adafactor.initialize(
            {"matrix": jnp.ones((16, 32), jnp.bfloat16)}
        )

    def update(current: adafactor.State, step: int) -> adafactor.State:
        return adafactor.advance(
            current,
            {"matrix": jnp.ones((16, 32), jnp.bfloat16)},
            step,
            jnp.float32(1e-3),
            123,
        )

    state = update(initial(), 0)
    path = full_state.save(tmp_path, state, 1, "experiment")
    assert full_state.latest(tmp_path) == 1
    with pytest.raises(ValueError, match="identity"):
        full_state.restore(tmp_path, initial(), 1, "wrong")
    loaded = full_state.restore(tmp_path, initial(), 1, "experiment")
    for before, after in zip(update(state, 1), update(loaded, 1), strict=True):
        np.testing.assert_array_equal(before["matrix"], after["matrix"])
    (path / "state-00000.safetensors").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        full_state.restore(tmp_path, initial(), 1, "experiment")


def test_full_cpu_probe_and_resume(tmp_path: Path) -> None:
    """Run both speech and language towers through the publication path."""

    def run(limit: int | None) -> Path | None:
        return train_full.run(
            model=None,
            data=None,
            output=tmp_path,
            steps=3,
            context=1,
            rows=1,
            epochs=1,
            platform="cpu",
            smoke=True,
            max_steps=limit,
            trace_phases=limit is not None,
        )

    assert run(1) is None
    assert full_state.latest(tmp_path / "checkpoints") == 1
    selected = run(None)
    assert selected == tmp_path / "checkpoints/step-00000002"
    report = json.loads(
        (tmp_path / "selected.json").read_text(encoding="utf-8")
    )
    assert report["selected_step"] == 2
    probe, resumed = [
        event
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
        if "loss" in (event := json.loads(line))
    ]
    assert probe["gradient_seconds"] > 0 and probe["optimizer_seconds"] > 0
    assert probe["updates_per_second"] == pytest.approx(
        1 / (probe["gradient_seconds"] + probe["optimizer_seconds"])
    )
    assert resumed["updates_per_second"] > 0
    assert "gradient_seconds" not in resumed
    assert "optimizer_seconds" not in resumed
    assert (tmp_path / "evaluations/adapted-test.json").is_file()
