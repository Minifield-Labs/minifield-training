"""CPU fixture for checkpoint continuation and turn-adapter export."""

import dataclasses
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.turn_detection import train
from examples.turn_detection import train_model
from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import text


def _decision(base: types.Parameters) -> jax.Array:
    """Score a separate text request on the original adapter-free path."""
    cfg, _, _ = train_model.tiny()
    tokens = jnp.asarray([[1, 4, 9, 3, 7]])
    return text.logits(
        cfg,
        base,
        {},
        text.embed(base, tokens),
        jnp.asarray([[4]]),
        jnp.asarray([41, 42]),
    )


@pytest.mark.parametrize("mode", ("lora", "upper"))
def test_resume_and_export(tmp_path: Path, mode: str) -> None:
    """Two committed updates across calls, full reload and scored test rows."""
    settings = train.Settings(
        rows=jax.device_count(),
        rank=2,
        steps=3,
        context=1,
        epochs=1,
        smoke=True,
        mode=mode,
    )
    run = train.prepare(settings, tmp_path, "cpu")
    before = _decision(run.evaluator.base)
    assert train.train(run, max_steps=1) is None
    assert not run.evaluator.directory.exists()
    first, cursor = run.restore(tmp_path / "checkpoints" / "step-00000001")
    assert cursor.next_batch == int(first["step"]) == 1
    assert any(
        np.any(np.asarray(value))
        for key, value in first["params"].items()
        if key.endswith(".lora_B")
    )
    if mode == "upper":
        encoder_keys = set(audio.tiny_shapes(full=False))
        assert encoder_keys.isdisjoint(run.evaluator.base)
        assert encoder_keys <= first["params"].keys()
        for prefix in audio.UPPER_PREFIXES:
            assert any(
                np.any(np.asarray(first["m"][key]))
                and not np.array_equal(first["params"][key], run.initial[key])
                for key in encoder_keys
                if key.startswith(prefix)
            )
    else:
        assert (
            "mode"
            not in json.loads((tmp_path / "run.json").read_text())["settings"]
        )
    assert train.train(run) == tmp_path / "adapter"
    np.testing.assert_array_equal(_decision(run.evaluator.base), before)
    metrics = json.loads(
        (tmp_path / "evaluations" / "adapted-test.json").read_text(
            encoding="utf-8"
        )
    )
    assert "synthetic_student/macro_f1" in metrics
    assert "human_student/macro_f1" not in metrics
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


def test_human_selection_requires_opt_in_and_annotations(
    tmp_path: Path,
) -> None:
    """A few available human labels cannot silently switch the criterion."""
    settings = train.Settings(rows=jax.device_count(), smoke=True)
    assert settings.metric == "agreement/macro_f1"
    explicit = dataclasses.replace(settings, select_human=True)
    assert explicit.metric == "human_student/macro_f1"
    with pytest.raises(ValueError, match="no human annotations"):
        train.prepare(explicit, tmp_path, "cpu")


def test_gpu_rejects_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit GPU request must stop before allocating a CPU model."""
    monkeypatch.setattr(
        jax, "devices", lambda: [SimpleNamespace(platform="cpu", id=0)]
    )
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--platform",
            "gpu",
            "--smoke",
            "--rows",
            "1",
            "--output",
            str(tmp_path),
        ],
    )
    with pytest.raises(RuntimeError, match="Expected one gpu"):
        train.main()
    assert not (tmp_path / "run.json").exists()
