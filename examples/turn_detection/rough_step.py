"""Warm-start the rough audio experiment from the staged BF16 checkpoint."""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
from safetensors import safe_open

from examples.turn_detection import full_gradient
from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import text
from minifield_training.optimizers import adafactor
from minifield_training.optimizers import schedule


def initialize(checkpoint: Path) -> adafactor.State:
    """Load the packed model from verified shards with fresh moments."""
    cfg = text.Config()
    shapes = (
        text.shapes(cfg) | audio.projector_shapes() | audio.encoder_shapes()
    )
    flat = {k: jax.ShapeDtypeStruct(v, jnp.bfloat16) for k, v in shapes.items()}
    expected = jax.eval_shape(lambda p: text.pack(cfg, p), flat)
    params: types.Parameters = {}
    for shard in sorted(checkpoint.glob("state-*.safetensors")):
        with safe_open(shard, framework="flax", backend="pread") as source:
            for key in source.keys():
                if not key.startswith("params/"):
                    continue
                name = key.removeprefix("params/")
                if name in params or name not in expected:
                    raise ValueError(f"Unexpected parameter: {name}")
                value = jnp.asarray(source.get_tensor(key))
                if value.shape != expected[name].shape:
                    raise ValueError(f"Wrong parameter shape: {name}")
                params[name] = value
    if len(params) != 270 or params.keys() != expected.keys():
        raise ValueError("Incomplete d1-Omni checkpoint")
    return adafactor.initialize(params)


def advance(
    state: adafactor.State,
    gradient: full_gradient.Gradient,
    batch: types.DeviceBatch,
    index: int,
    total: int,
) -> tuple[adafactor.State, float, float]:
    """Apply one zero-based update and report its loss and learning rate."""
    if not 0 <= index < total:
        raise ValueError("Update index outside the training schedule")
    rates = schedule.WarmupCosine(int(0.03 * total), total)
    rate = rates.factor(jnp.asarray(index)) * 2e-6
    loss, gradients = gradient(state.params, batch)
    value = float(loss)
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite full-model loss")
    updated = adafactor.advance(
        state, gradients, index, rate, 43, consume_gradients=True
    )
    return updated, value, float(rate)
