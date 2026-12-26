"""Bounded extraction of pre-projector features from one conversation."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio

_STEP = 5120
_TAIL = 240
_CONTEXT = audio.FULL_CONTEXT
_BLOCK = 128


@functools.partial(jax.jit, static_argnums=(4,))
def _block(
    weights: types.Parameters | None,
    waveform: jax.Array,
    filters: jax.Array,
    offset: jax.Array,
    retain: bool,
) -> tuple[jax.Array, ...]:
    mel = audio.log_mel(waveform, filters)
    if weights is None:
        return (mel.T.reshape(_BLOCK, 32, 128),)
    lower, final = audio.encode_stages(weights, mel[None], offset)
    result = (final.reshape(_BLOCK, 4, -1),)
    if retain:
        return (
            *result,
            lower.reshape(_BLOCK, 4, -1),
            mel.T.reshape(_BLOCK, 32, 128),
        )
    return result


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
    return stages(weights, pcm, filters, retain=False)[0]


def mels(
    pcm: npt.NDArray[np.float32], filters: npt.ArrayLike
) -> npt.NDArray[np.float32]:
    """Retain only the full training input using the same block boundaries."""
    return stages(None, pcm, filters, retain=False)[0]


def stages(
    weights: types.Parameters | None,
    pcm: npt.NDArray[np.float32],
    filters: npt.ArrayLike,
    *,
    retain: bool = True,
) -> tuple[npt.NDArray[np.float32], ...]:
    """Extract encoder stages or just the mel input when weights are absent."""
    steps, tail = divmod(pcm.size - _TAIL, _STEP)
    if pcm.ndim != 1 or steps < 1 or tail or not np.isfinite(pcm).all():
        raise ValueError(
            "Expected finite mono PCM of length 5120 * steps + 240"
        )
    bank = jnp.asarray(filters, dtype=jnp.float32)
    parts: list[list[npt.NDArray[np.float32]]] = [
        [] for _ in range(3 if retain and weights is not None else 1)
    ]
    start = 0
    while start < steps:
        count = min(steps - start, _BLOCK)
        chunk = pcm[start * _STEP : (start + count) * _STEP + _TAIL]
        padded = np.pad(chunk, (0, (_BLOCK - count) * _STEP))
        block = _block(
            weights, jnp.asarray(padded), bank, jnp.int32(start * 4), retain
        )
        skip = _CONTEXT if start else 0
        for target, value in zip(parts, block, strict=True):
            target.append(
                np.asarray(value, dtype=np.float32)[skip:count].copy()
            )
        if start + count == steps:
            break
        start += _BLOCK - _CONTEXT
    return tuple(np.concatenate(arrays, axis=0) for arrays in parts)
