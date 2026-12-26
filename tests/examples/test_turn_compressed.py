"""Whole-model precision views, byte persistence and merged LoRA factors."""

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.turn_detection import compressed
from minifield_training.artifacts import files
from minifield_training.checkpoints import bundle
from minifield_training.core import parameters
from minifield_training.kernels import types
from minifield_training.layers import lora
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import pretrained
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


@pytest.mark.parametrize(
    ("placement", "count"), [("all", 144), ("attention", 92), ("conv", 56)]
)
def test_stacked_merge_and_qat(placement: str, count: int) -> None:
    """Every packed projection receives its adapter and STE gradient."""
    cfg = text.Config(hidden=8, heads=2, kv_heads=1, vocab=16, intermediate=16)
    shapes = text.shapes(cfg) | audio.projector_shapes(8, 8)
    flat = {
        k: jnp.broadcast_to(
            jnp.arange(shape[-1], dtype=jnp.bfloat16) + 1, shape
        )
        for k, shape in shapes.items()
    }
    weights = text.pack(cfg, flat)
    adapters = text.init_lora(
        cfg, jax.random.key(14), rank=2, placement=placement
    ) | audio.init_lora(flat, jax.random.key(15), rank=2)
    adapters = {k: v + 0.1 for k, v in adapters.items()}
    layer = "3.conv.out_proj" if placement == "conv" else "2.self_attn.q_proj"
    stem = "model.language_model.layers." + layer
    x = jnp.arange(1, 9, dtype=jnp.float32)
    adapters[stem + ".lora_A"] = jnp.stack((x, jnp.ones_like(x)))
    adapters[stem + ".lora_B"] = jnp.stack((jnp.ones_like(x), 2 * x), axis=1)
    merged = compressed.merge(weights, adapters, 4.0, placement)
    ungrouped = compressed.merge(flat, adapters, 4.0, placement)
    np.testing.assert_array_equal(
        ungrouped[stem + ".weight"], 4 * x[:, None] + 3 * x
    )
    packed = text.pack(cfg, ungrouped)
    for key in packed:
        np.testing.assert_array_equal(merged[key], packed[key])
    prepared = compressed.apply(
        weights, "int4", skip_lora=True, placement=placement
    )
    effective = compressed.merge(prepared, adapters, 4.0, placement, qat=True)
    for key, value in compressed.apply(merged, "int4").items():
        np.testing.assert_array_equal(value, effective[key])

    def loss(factors: types.Parameters) -> jax.Array:
        result = compressed.merge(prepared, factors, 4.0, placement, qat=True)
        return sum(
            (x.astype(jnp.float32).sum() for x in result.values()),
            jnp.asarray(0.0),
        )

    gradients = jax.grad(loss)(adapters)
    assert len(gradients) == count
    assert all(jnp.isfinite(x).all() and jnp.any(x) for x in gradients.values())
    if placement != "all":
        with pytest.raises(ValueError, match="Missing adapter pair"):
            compressed.merge(weights, adapters, 4.0)
    del adapters["model.audio_projector.linear_2.lora_B"]
    with pytest.raises(ValueError, match="Missing adapter pair"):
        compressed.merge(weights, adapters, 4.0, placement)


@pytest.mark.parametrize(
    ("placement", "rank", "count"),
    [
        ("all", 32, 10_018_816),
        ("attention", 64, 9_814_016),
        ("conv", 64, 10_665_984),
    ],
)
def test_adapter_inventory(
    tmp_path: Path, placement: str, rank: int, count: int
) -> None:
    """Round-trip rank 1 at release dimensions, scaling counts by trial rank."""
    settings: dict[str, object] = {"rank": 1}
    if placement != "all":
        settings["placement"] = placement
    recipe = {
        "format": "minifield.turn-lora/1",
        "settings": settings,
        "alpha": 2,
        "source": dataclasses.asdict(pretrained.BASE),
    }
    files.write_json(tmp_path / "run.json", recipe)
    targets = text.lora_shapes(text.Config(), placement=placement)
    targets.update(
        {k: s for k, s in audio.projector_shapes().items() if len(s) == 2}
    )
    factors = lora.init(targets, jax.random.key(82), rank=1)
    inventory = parameters.build_inventory(
        {k: v.shape for k, v in factors.items()},
        format_id="minifield.turn-lora/1",
        decayed_names=frozenset(factors),
        source_dtype="float32",
    )
    bundle.save(
        tmp_path / "adapter",
        factors,
        inventory,
        metadata=recipe,
        assets={},
        source_model=pretrained.BASE.model_id,
        source_revision=pretrained.BASE.revision,
    )
    loaded, alpha = compressed.load_adapter("lora", tmp_path)
    assert alpha == 2 and loaded.keys() == factors.keys()
    assert rank * sum(v.size for v in loaded.values()) == count


def test_placement_is_canonical() -> None:
    """Unknown placements and redundant recipe fields fail closed."""
    with pytest.raises(ValueError, match="placement"):
        text.init_lora(text.Config(), jax.random.key(0), placement="ffn")
    for value in ("all", "Attention", "", None, True):
        with pytest.raises(ValueError, match="placement"):
            compressed.placement_for({"placement": value})
