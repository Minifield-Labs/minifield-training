"""Compare the released Torch towers and causal scoring path to JAX on CPU."""

from typing import Any

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from examples.turn_detection import train_model
from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import text

# Cross both the encoder's 32-token and the decoder's 256-token windows.
_STEPS = 44
type Reference = dict[str, npt.NDArray[np.float32]]


def reference(
    torch: Any, model: Any, extractor: Any, layout: train_model.Template
) -> Reference:
    """Use a local eval-mode FP32 checkpoint and its own extractor.

    Inject the notebook's Torch objects so the training wheel never imports
    Torch or runs custom model code. Only CPU arrays outlive this call.
    """
    wave = (
        np.random.default_rng(917)
        .normal(scale=0.05, size=_STEPS * 5120 + 240)
        .astype(np.float32)
    )
    features = extractor(wave, sampling_rate=16000, return_tensors="pt")
    mel = features["input_features"]
    body = model.model
    with torch.inference_mode():
        encoder, _ = body.audio_encoder(mel, torch.tensor([mel.shape[-1]]))
        projected = body.audio_projector(encoder)
        stream = body.language_model
        # Construct one row explicitly, independent of the training batch.
        tokens = list(layout.prefix)
        for step in range(_STEPS):
            tokens.extend([layout.playback[step % 2], 0, 0, 0, 0, layout.slot])
        hidden = stream.embed_tokens(torch.tensor([tokens]))
        for step in range(_STEPS):
            begin = len(layout.prefix) + step * 6 + 1
            hidden[:, begin : begin + 4] = projected[:, 4 * step : 4 * step + 4]
        states = stream(inputs_embeds=hidden, use_cache=False).last_hidden_state
        answers = states[:, len(layout.prefix) + 5 :: 6]
        scores = answers @ stream.embed_tokens.weight[list(layout.choices)].T
        return {
            "wave": wave,
            "filters": np.asarray(extractor.mel_filters, dtype=np.float32),
            "mel": mel.numpy(),
            "encoder": encoder.numpy(),
            "projector": projected.numpy(),
            "logits": scores.numpy(),
        }


def compare(
    oracle: Reference, weights: types.Parameters, layout: train_model.Template
) -> dict[str, float]:
    """Check FP32 end-to-end parity and return max absolute errors by stage."""
    if any(value.dtype != jnp.float32 for value in weights.values()):
        raise ValueError("CPU parity requires frozen weights expanded to FP32")
    actual = {}
    actual["mel"] = audio.log_mel(
        jnp.asarray(oracle["wave"]), jnp.asarray(oracle["filters"])
    )[None]
    actual["encoder"] = audio.encode(weights, actual["mel"])
    actual["projector"] = audio.project(weights, actual["encoder"])
    batch = {
        "audio": actual["encoder"].reshape(1, _STEPS, 4, -1),
        "input_ids": (jnp.arange(_STEPS) % 2)[None],
    }
    actual["logits"] = train_model.forward(
        text.Config(), layout, weights, {}, batch
    )
    bounds = {"mel": 2e-5, "encoder": 2e-3, "projector": 2e-3, "logits": 5e-3}
    errors = {}
    for name, limit in bounds.items():
        result = np.asarray(actual[name])
        np.testing.assert_allclose(
            result,
            oracle[name],
            atol=limit,
            rtol=0,
            equal_nan=False,
            err_msg=name,
        )
        errors[name] = float(np.max(np.abs(result - oracle[name])))
    return errors
