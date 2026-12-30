"""Placement coverage in the grouped BF16 rounding audit."""

import jax
import jax.numpy as jnp
import pytest

from examples.turn_detection import merge_check
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import text


@pytest.mark.parametrize("placement", ["attention", "conv"])
def test_rounding_report(placement: str) -> None:
    """Count each selected dense weight once, including both projector maps."""
    cfg = text.Config(hidden=8, heads=2, kv_heads=1, vocab=16, intermediate=16)
    shapes = text.lora_shapes(cfg, placement=placement)
    shapes.update(
        {k: s for k, s in audio.projector_shapes(8, 8).items() if len(s) == 2}
    )
    flat = {k: jnp.ones(s, jnp.bfloat16) for k, s in shapes.items()}
    base = text.pack(cfg, flat)
    factors = text.init_lora(
        cfg, jax.random.key(7), rank=1, placement=placement
    ) | audio.init_lora(flat, jax.random.key(8), rank=1)
    tiny = {k: jnp.full_like(v, 0.01) for k, v in factors.items()}
    report = merge_check.rounding_report(base, tiny, 2.0)
    expected = sum(v.size for v in flat.values())
    assert report["nonzero"] == report["rounded_away"] == expected
    del tiny["model.audio_projector.linear_1.lora_A"]
    with pytest.raises(ValueError, match="Unused adapter tensors"):
        merge_check.rounding_report(base, tiny, 2.0)
