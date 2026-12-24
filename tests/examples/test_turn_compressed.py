"""Whole-model precision views, byte persistence and merged LoRA factors."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.turn_detection import compressed
from minifield_training.kernels import types
from minifield_training.models.d1_omni import text


@pytest.mark.parametrize("precision", ["bf16", "fp8", "int8", "int4"])
def test_archive_roundtrip(precision: str, tmp_path: Path) -> None:
    """Cover pointwise, dense, grouped and exempt tensors together."""
    key = jax.random.key(91)
    q_proj = "model.language_model.groups.0.self_attn.q_proj.weight"
    weights = {
        "model.audio_encoder.downsample.lin_mid.weight": jax.random.normal(
            key, (8, 16, 1, 1)
        ),
        "model.audio_encoder.lfm.layers.4.conv.conv.weight": jax.random.normal(
            key, (16, 1, 3)
        ),
        "model.language_model.groups.1.operator_norm.weight": jnp.ones((5, 16)),
        q_proj: jax.random.normal(key, (5, 8, 128)),
        "model.language_model.embed_tokens.weight": jax.random.normal(
            key, (8, 16)
        ),
        "model.audio_projector.linear_1.weight": jax.random.normal(
            key, (16, 8)
        ),
    }
    root = tmp_path / "artifact"
    compressed.save(root, weights, precision, {"step": 1})
    actual = compressed.load(root, weights, precision)
    expected = compressed.apply(weights, precision)
    for name in weights:
        assert actual[name].dtype == jnp.bfloat16
        np.testing.assert_array_equal(actual[name], expected[name])
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    coverage = manifest["coverage"]
    assert coverage["quantized_tensors"] == (0 if precision == "bf16" else 4)
    assert coverage["bf16_bytes"] + 2 * coverage[
        "quantized_parameters"
    ] == 2 * sum(w.size for w in weights.values())
    with pytest.raises(FileExistsError):
        compressed.save(root, weights, precision, {})
    (root / "weights-00000.safetensors").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        compressed.load(root, weights, precision)


def test_stacked_merge_and_qat() -> None:
    """Every packed projection receives its adapter and STE gradient."""
    cfg = text.Config(hidden=8, heads=2, kv_heads=1, vocab=16, intermediate=16)
    flat = {
        k: jnp.full(shape, 0.125, jnp.bfloat16)
        for k, shape in text.shapes(cfg).items()
    }
    weights = text.pack(cfg, flat)
    adapters = text.init_lora(cfg, jax.random.key(14), rank=2)
    adapters = {k: v + 0.1 for k, v in adapters.items()}
    merged = compressed.merge(weights, adapters, 4.0)
    packed = text.pack(cfg, compressed.merge(flat, adapters, 4.0))
    for key in packed:
        np.testing.assert_array_equal(merged[key], packed[key])
    prepared = compressed.apply(weights, "int4", skip_lora=True)
    effective = compressed.merge(prepared, adapters, 4.0, qat=True)
    for key, value in compressed.apply(merged, "int4").items():
        np.testing.assert_array_equal(value, effective[key])

    def loss(factors: types.Parameters) -> jax.Array:
        result = compressed.merge(prepared, factors, 4.0, qat=True)
        return sum(
            (x.astype(jnp.float32).sum() for x in result.values()),
            jnp.asarray(0.0),
        )

    gradients = jax.grad(loss)(adapters)
    assert len(gradients) == 140
    assert all(jnp.isfinite(x).all() and jnp.any(x) for x in gradients.values())
