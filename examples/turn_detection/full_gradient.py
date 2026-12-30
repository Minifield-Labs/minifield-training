"""Split full turn-model backpropagation at the encoder feature boundary."""

from collections.abc import Callable
import functools

import jax
import jax.numpy as jnp

from examples.turn_detection import train_model
from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import text

type Gradient = Callable[
    [types.Parameters, types.DeviceBatch], tuple[jax.Array, types.Parameters]
]

_encode = functools.partial(audio.audio_features, full=True, scan=True)
_features = jax.jit(_encode)


@jax.jit
def _backward(
    encoder: types.Parameters,
    mel: jax.Array,
    start: jax.Array,
    cotangent: jax.Array,
) -> types.Parameters:
    """Recompute the encoder and pull back only through its weights."""
    _, pullback = jax.vjp(lambda p: _encode(p, mel, start), encoder)
    gradients: types.Parameters
    (gradients,) = pullback(cotangent)
    return gradients


def build(
    cfg: text.Config,
    layout: train_model.Template,
    balance: tuple[float, ...],
    *,
    trace: bool = False,
    label_weight: float = 1.0,
) -> Gradient:
    """Keep all model tensors dynamic across three smaller compilations."""
    predict = functools.partial(train_model.forward, cfg, layout)

    def loss(
        weights: types.Parameters, features: jax.Array, batch: types.DeviceBatch
    ) -> jax.Array:
        numerator, mass = train_model.objective(
            predict,
            balance,
            weights,
            {},
            {**batch, "audio": features},
            label_weight=label_weight,
        )
        return numerator / jnp.where(mass > 0, mass, jnp.nan)

    differentiate = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))

    def gradient(
        params: types.Parameters, batch: types.DeviceBatch
    ) -> tuple[jax.Array, types.Parameters]:
        encoder = {}
        language = {}
        for name, weight in params.items():
            if name.startswith("model.audio_encoder."):
                encoder[name] = weight
            else:
                language[name] = weight
        targets = batch.copy()
        mel = targets.pop("audio")
        start = targets.pop("audio_start")
        if trace:
            print("Full gradient: encoder forward", flush=True)
        features = _features(encoder, mel, start)
        features.block_until_ready()
        if trace:
            print("Full gradient: projector and language backward", flush=True)
        value, (gradients, cotangent) = differentiate(
            language, features, targets
        )
        cotangent.block_until_ready()
        if trace:
            print("Full gradient: encoder backward", flush=True)
        speech = _backward(encoder, mel, start, cotangent)
        jax.block_until_ready(speech)  # type: ignore[no-untyped-call]
        gradients.update(speech)
        return value, gradients

    return gradient
