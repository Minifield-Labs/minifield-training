"""CPU checks for d1's stride alignment and frozen-feature adapter route."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.turn_detection import audio_cache
from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio

_DOWN = "model.audio_encoder.downsample."
_PROJECT = "model.audio_projector."


def test_checkpoint_inventory() -> None:
    """Check independently counted tensor totals from the pinned header."""
    encoder = audio.encoder_shapes()
    projector = audio.projector_shapes()
    assert len(encoder) == 170
    assert sum(map(math.prod, encoder.values())) == 109_505_344
    assert len(projector) == 6
    assert sum(map(math.prod, projector.values())) == 5_772_800
    assert audio.LEFT_TOKENS == 238


def test_complete_frames() -> None:
    """The periodic Hann window has DC amplitude 200 on unit input."""
    bank = jnp.zeros((201, 128)).at[0, 0].set(1)
    features = audio.log_mel(jnp.ones(5360), bank)
    assert features.shape == (128, 32)
    np.testing.assert_allclose(
        features[0], (math.log10(40000) + 4) / 4, atol=1e-6
    )
    np.testing.assert_allclose(features[1:], -2, atol=1e-6)
    with pytest.raises(ValueError, match="complete STFT"):
        audio.log_mel(jnp.ones(5359), bank)


def test_last_receptive_frame() -> None:
    """Three last-tap kernels must read exactly frames 7, 15, 23 and 31."""
    weights = {}
    for name in ("conv_in", "conv_mid", "lin_mid", "conv_end", "lin_end"):
        side = 3 if name.startswith("conv") else 1
        weights[_DOWN + name + ".weight"] = (
            jnp.zeros((1, 1, side, side)).at[0, 0, -1, -1].set(1)
        )
        weights[_DOWN + name + ".bias"] = jnp.zeros(1)
    weights[_DOWN + "lin_out.weight"] = jnp.eye(16)[..., None]
    weights[_DOWN + "lin_out.bias"] = jnp.zeros(16)
    ramp = jnp.arange(128 * 32).reshape(1, 128, 32) / 1024
    values = np.asarray(ramp[0, 7::8, 7::8]).T
    for _ in range(3):
        values = values / (1 + np.exp(-values))
    np.testing.assert_allclose(
        audio.downsample(weights, ramp), values[None], rtol=2e-6, atol=1e-7
    )
    with pytest.raises(ValueError, match="complete mel"):
        audio.downsample(weights, ramp[:, :, :-1])


def test_trainable_projection() -> None:
    """Compare exact GELU and affine LayerNorm, then check the LoRA gradient."""
    weights = {
        _PROJECT + "layer_norm.weight": jnp.ones(2),
        _PROJECT + "layer_norm.bias": jnp.zeros(2),
        _PROJECT + "linear_1.weight": jnp.eye(2),
        _PROJECT + "linear_1.bias": jnp.asarray([0.5, 1.0]),
        _PROJECT + "linear_2.weight": jnp.eye(2),
        _PROJECT + "linear_2.bias": jnp.asarray([-0.75, 2.0]),
    }
    adapters = audio.init_lora(weights, jax.random.key(1), rank=1)
    frames = jnp.asarray([[0.0, 2.0]])

    def output(params: types.Parameters) -> jax.Array:
        return audio.project(weights, frames, params, alpha=1.0)

    def gelu(x: float) -> float:
        return x * (1 + math.erf(x / math.sqrt(2))) / 2

    scaled = 1 / math.sqrt(1 + 1e-5)
    expected = [[gelu(0.5 - scaled) - 0.75, gelu(1 + scaled) + 2]]
    np.testing.assert_allclose(output(adapters), expected, atol=1e-6)
    gradients = jax.grad(lambda p: output(p).sum())(adapters)
    for name, grad in gradients.items():
        assert jnp.all(jnp.isfinite(grad))
        assert bool(jnp.any(grad)) == name.endswith(".lora_B")


def _toy_encoder() -> types.Parameters:
    """Use the full operator schedule with smaller widths."""
    rng = np.random.default_rng(117)
    sizes = {256: 1, 4096: 16, 768: 4, 2304: 12, 1792: 8, 384: 2, 96: 2}
    weights = {}
    for name, shape in audio.encoder_shapes().items():
        dims = tuple(sizes.get(axis, axis) for axis in shape)
        values = np.ones(dims) if "norm" in name else rng.normal(0, 0.2, dims)
        weights[name] = jnp.asarray(values, dtype=jnp.float32)
    return weights


def test_block_cache() -> None:
    """Overlap preserves full-history outputs and excludes later speech."""
    rng = np.random.default_rng(41)
    wave = rng.normal(size=130 * 5120 + 240).astype(np.float32)
    bank = rng.uniform(size=(201, 128)).astype(np.float32)
    weights = _toy_encoder()
    cache = audio_cache.extract(weights, wave, bank)
    assert cache.shape == (130, 4, 4)
    mel = audio.log_mel(jnp.asarray(wave), jnp.asarray(bank))
    full = audio.encode(weights, mel[None])
    np.testing.assert_allclose(cache, full.reshape(cache.shape), atol=1e-5)
    wave[5120 + 240 :] = 0
    replay = audio_cache.extract(weights, wave[: 2 * 5120 + 240], bank)
    np.testing.assert_array_equal(replay[0], cache[0])
    assert not np.allclose(replay[1], cache[1])
    with pytest.raises(ValueError, match="finite mono"):
        audio_cache.extract(weights, wave[:-1], bank)


@pytest.mark.parametrize("full", [False, True])
def test_encoder_training_windows(full: bool) -> None:
    """Check padded and interior windows and all layer gradients."""
    rng = np.random.default_rng(93)
    weights = _toy_encoder()
    selected = (
        weights
        if full
        else {
            k: v
            for k, v in weights.items()
            if k.startswith(audio.UPPER_PREFIXES)
        }
    )
    assert selected.keys() == audio.tiny_shapes(full=full).keys()
    assert audio.upper_shapes().keys() <= weights.keys()
    context = 60 if full else 16
    mel = jnp.asarray(rng.normal(size=(1, 128, 32 * 69)), jnp.float32)
    lower, final = audio.encode_stages(weights, mel)
    complete = (
        mel[0].T.reshape(69, 32, 128) if full else lower.reshape(69, 4, -1)
    )
    # Poison negative times to check masking of every biased stride.
    windows = jnp.stack(
        [
            jnp.pad(
                complete[:3],
                ((context, 0), (0, 0), (0, 0)),
                constant_values=5.0,
            ),
            complete[65 - context : 68],
        ]
    )
    starts = jnp.array([-context, 65 - context], jnp.int32)

    def forward(params: types.Parameters) -> jax.Array:
        return audio.audio_features(params, windows, starts, full=full)

    expected = final.reshape(69, 4, -1)
    np.testing.assert_allclose(
        forward(selected),
        jnp.stack([expected[:3], expected[65:68]]),
        atol=1e-5,
    )
    gradients = jax.jit(jax.grad(lambda params: forward(params).sum()))(
        selected
    )
    for key, value in gradients.items():
        assert np.isfinite(value).all() and np.any(value), key
    low = forward({k: v.astype(jnp.bfloat16) for k, v in selected.items()})
    assert low.dtype == jnp.bfloat16 and np.isfinite(low).all()


def test_full_scan_gradients() -> None:
    """Compare all VJP leaves against the original 17-layer encoder."""
    rng = np.random.default_rng(733)
    weights = _toy_encoder()
    mel = jnp.asarray(rng.normal(size=(2, 63, 32, 128)), jnp.float32)
    starts = jnp.asarray([-60, 5], jnp.int32)
    direction = jnp.asarray(rng.normal(size=(2, 3, 4, 4)), jnp.float32)

    def score(
        params: types.Parameters, frames: jax.Array, scan: bool
    ) -> tuple[jax.Array, jax.Array]:
        features = audio.audio_features(
            params, frames, starts, full=True, scan=scan
        )
        return jnp.sum(features * direction), features

    differentiate = jax.jit(
        jax.value_and_grad(score, argnums=(0, 1), has_aux=True),
        static_argnums=(2,),
    )
    (_, ref), (expected, dmel) = differentiate(weights, mel, False)
    (_, actual), (grads, dframes) = differentiate(weights, mel, True)
    np.testing.assert_allclose(actual, ref, rtol=3e-5, atol=1e-5)
    np.testing.assert_allclose(dframes, dmel, rtol=1e-4, atol=1e-5)
    assert grads.keys() == expected.keys() == audio.encoder_shapes().keys()
    for name, value in expected.items():
        assert np.isfinite(value).all() and np.any(value), name
        np.testing.assert_allclose(
            grads[name], value, rtol=1e-4, atol=1e-5, err_msg=name
        )
