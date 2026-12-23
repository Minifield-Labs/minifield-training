"""Bounded extraction of pre-projector features from one conversation."""

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio

_STEP = 5120
_TAIL = 240
_CONTEXT = (audio.LEFT_TOKENS + 3) // 4
_BLOCK = 128


@jax.jit
def _block(
    weights: types.Parameters,
    waveform: jax.Array,
    filters: jax.Array,
    offset: jax.Array,
) -> jax.Array:
    mel = audio.log_mel(waveform, filters)
    state = audio.encode(weights, mel[None], offset)
    return state.reshape(_BLOCK, 4, -1)


def extract(
    weights: types.Parameters,
    pcm: npt.NDArray[np.float32],
    filters: npt.ArrayLike,
) -> npt.NDArray[np.float32]:
    """Encode complete 320 ms steps of 16 kHz PCM, retaining 15 ms overlap.

    Pass the verified encoder weights only and the released extractor's
    mel_filters. Each call starts a fresh stream. Drop partial steps before
    calling so the caller controls the duration shared with supervision.
    """
    steps, tail = divmod(pcm.size - _TAIL, _STEP)
    if pcm.ndim != 1 or steps < 1 or tail or not np.isfinite(pcm).all():
        raise ValueError(
            "Expected finite mono PCM of length 5120 * steps + 240"
        )
    bank = jnp.asarray(filters, dtype=jnp.float32)
    parts = []
    start = 0
    while start < steps:
        count = min(steps - start, _BLOCK)
        chunk = pcm[start * _STEP : (start + count) * _STEP + _TAIL]
        padded = np.pad(chunk, (0, (_BLOCK - count) * _STEP))
        block = _block(weights, jnp.asarray(padded), bank, jnp.int32(start * 4))
        skip = _CONTEXT if start else 0
        parts.append(np.asarray(block[skip:count], dtype=np.float32))
        if start + count == steps:
            break
        start += _BLOCK - _CONTEXT
    return np.concatenate(parts, axis=0)
