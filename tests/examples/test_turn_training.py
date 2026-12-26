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
    recipe = json.loads((tmp_path / "run.json").read_text())["settings"]
    if mode == "upper":
        assert recipe["mode"] == "upper"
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
        assert "mode" not in recipe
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
    config = tmp_path / "adapter/config.json"
    result = json.loads(config.read_bytes())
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
    assert train.train(run) == config.parent
    for change in ({"step": 1}, {"step": 2.0}, {"alpha": 8}):
        config.write_text(json.dumps(result | change), encoding="utf-8")
        with pytest.raises(ValueError, match="Adapter metadata"):
            train.train(run)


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


def test_trial_controls_and_trace(tmp_path: Path) -> None:
    """Keep original class weights and unchanged evaluation enrollment."""
    settings = train.Settings(
        rows=jax.device_count(),
        rank=2,
        steps=3,
        context=1,
        epochs=1,
        smoke=True,
    )
    control = train.prepare(settings, tmp_path / "control", "cpu")
    control_recipe = json.loads((control.output / "run.json").read_text())
    assert control_recipe["settings"] == {
        "rows": jax.device_count(),
        "rank": 2,
        "steps": 3,
        "context": 1,
        "epochs": 1,
        "seed": 43,
        "learning_rate": 1e-4,
        "microbatches": 1,
        "smoke": True,
        "select_human": False,
    }
    trial = dataclasses.replace(
        settings, placement="attention", checkpoint_every=2, rare_extra=0.5
    )
    run = train.prepare(trial, tmp_path, "cpu")
    assert json.loads((tmp_path / "run.json").read_text())["settings"] == {
        **control_recipe["settings"],
        "placement": "attention",
        "checkpoint_every": 2,
        "rare_extra": 0.5,
    }
    assert run.metadata["class_weights"] == control.metadata["class_weights"]
    assert run.epoch_size == 3
    assert run.identity["data_sha256"] == control.identity["data_sha256"]
    for split in ("validation", "test"):
        assert [w.id for w in run.records[split]] == [
            w.id for w in control.records[split]
        ]
    assert any("audio_projector" in k for k in run.initial)
    assert any("self_attn" in k for k in run.initial)
    assert all(".conv." not in k for k in run.initial)
    assert (
        train.train(dataclasses.replace(run, trace=True))
        == tmp_path / "adapter"
    )
    assert sorted(
        p.name for p in (tmp_path / "checkpoints").glob("step-*")
    ) == [
        "step-00000002",
        "step-00000003",
    ]
    events = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    ends = [row for row in events if row.get("phase") == "optimizer.end"]
    assert len(ends) == 3 * jax.local_device_count()
    assert {row["update"] for row in ends} == {1, 2, 3}
    assert all("peak_bytes_in_use" in row for row in ends)
    with pytest.raises(ValueError, match="Run settings"):
        train.prepare(settings, tmp_path, "cpu")
    (tmp_path / "exposure.json").write_text("{}")
    with pytest.raises(ValueError, match="draws changed"):
        train.prepare(trial, tmp_path, "cpu")


def test_invalid_trial_controls() -> None:
    """Reject out-of-range repeats and incompatible training modes."""
    with pytest.raises(ValueError, match="lora mode"):
        train.Settings(rows=1, mode="upper", placement="conv")
    with pytest.raises(ValueError, match="lora mode"):
        train.Settings(rows=1, mode="full", rare_extra=0.1)
    with pytest.raises(ValueError, match="rare fraction"):
        train.Settings(rows=1, rare_extra=float("nan"))
    with pytest.raises(ValueError, match="checkpoint interval"):
        train.Settings(rows=1, checkpoint_every=0)
