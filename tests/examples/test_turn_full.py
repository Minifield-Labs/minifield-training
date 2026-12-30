"""Check full training, storage integrity and exact continuation."""

import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors import safe_open

from examples.turn_detection import full_gradient
from examples.turn_detection import full_state
from examples.turn_detection import train_data
from examples.turn_detection import train_full
from examples.turn_detection import train_model
from minifield_training.kernels import types
from minifield_training.optimizers import adafactor
from minifield_training.strategies import pretrained


@pytest.mark.parametrize(
    "bf16", [True, False], ids=["bf16-scan", "fp32-unrolled"]
)
def test_split_gradient_matches_joint_backpropagation(bf16: bool) -> None:
    """Check the BF16 training path and the original FP32 unrolled oracle."""
    cfg, layout, params = train_model.tiny(mode="full")
    dtype = jnp.bfloat16 if bf16 else jnp.float32
    params = {name: value.astype(dtype) for name, value in params.items()}
    records = train_data.tiny(1, mode="full")["train"]
    balance = train_data.balancing(records)
    strategy = train_data.batches(1, 4, 8, mode="full")
    _, last = strategy.iter_updates(records, seed=0, shuffle=False)
    batch = {k: jnp.asarray(v[0]) for k, v in last.microbatches.items()}
    predict = functools.partial(
        train_model.full_forward, cfg, layout, scan=bf16
    )

    def joint(
        weights: types.Parameters, inputs: types.DeviceBatch
    ) -> jax.Array:
        total, mass = train_model.objective(
            predict, balance, {}, weights, inputs
        )
        return total / mass

    expected, reference = jax.jit(jax.value_and_grad(joint))(params, batch)
    loss, gradients = full_gradient.build(cfg, layout, balance)(params, batch)
    np.testing.assert_allclose(loss, expected, rtol=1e-5)
    assert gradients.keys() == reference.keys() == params.keys()
    for name, actual in gradients.items():
        assert actual.shape == params[name].shape
        assert actual.dtype == reference[name].dtype == dtype
        np.testing.assert_allclose(
            np.asarray(actual, np.float32),
            np.asarray(reference[name], np.float32),
            rtol=1e-2 if bf16 else 1e-4,
            atol=1e-6,
            err_msg=name,
        )


def test_full_template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the release and trace its layout without retaining weights."""
    _, layout, _ = train_model.tiny()
    reads: list[object] = []

    def verify(*_args: object, **kwargs: object) -> dict[str, jax.Array]:
        reads.append(kwargs["retain"])
        return {}

    monkeypatch.setattr(pretrained, "load_frozen", verify)
    monkeypatch.setattr(train_model, "template", lambda _: layout)
    _, _, shapes = train_model.full_template(tmp_path)
    assert reads == [False]
    for leaf in shapes.values():
        assert isinstance(leaf, jax.ShapeDtypeStruct)
        assert leaf.dtype == jnp.bfloat16
    query = "model.language_model.groups.0.self_attn.q_proj.weight"
    assert shapes[query].shape == (5, 2048, 2048)
    assert shapes["model.audio_projector.linear_1.weight"].shape == (2048, 768)
    norm = "model.audio_encoder.lfm.embedding_norm.weight"
    assert shapes[norm].shape == (768,)


def test_checked_resume_and_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    monkeypatch.setattr(full_state, "_LIMIT", 16 * 32 * 2 + 16 * 4)
    state = update(initial(), 0)
    path = full_state.save(tmp_path, state, 1, "experiment")
    assert full_state.latest(tmp_path) == 1
    with safe_open(path / "state-00000.safetensors", framework="flax") as shard:
        assert set(shard.keys()) == {"params/matrix", "rows/matrix"}
    with pytest.raises(ValueError, match="identity"):
        full_state.restore(tmp_path, initial(), 1, "wrong")
    loaded = full_state.restore(
        tmp_path, jax.eval_shape(initial), 1, "experiment"
    )
    for before, after in zip(update(state, 1), update(loaded, 1), strict=True):
        np.testing.assert_array_equal(before["matrix"], after["matrix"])
    manifest = path / "manifest.json"
    original = manifest.read_bytes()
    for invalid in (True, 1.0):
        manifest.write_text(
            json.dumps(json.loads(original) | {"step": invalid}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="cursor"):
            full_state.restore(tmp_path, initial(), 1, "experiment")
    manifest.write_bytes(original)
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
