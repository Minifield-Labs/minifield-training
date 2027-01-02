"""Compare the packed image encoder to a block-ordered NumPy reference."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

from minifield_training.kernels import types
from minifield_training.models.d1_omni import vision

type Matrix = npt.NDArray[np.float64]
_TINY = vision.Config(
    hidden=16, heads=2, kv_heads=1, intermediate=20, projector=24, output=9
)
_TOWER = "model.vision_tower."
_MERGER = "model.multi_modal_projector."
_CELLS = [
    (r + y, c + x)
    for r in (0, 2)
    for c in (0, 2, 4)
    for y in (0, 1)
    for x in (0, 1)
]


def _norm(x: Matrix, gain: Matrix) -> Matrix:
    scale = np.sqrt(np.mean(x**2, -1, keepdims=True) + 1e-5)
    return np.asarray(x * gain / scale)


def _attention(x: Matrix, weights: dict[str, Matrix]) -> Matrix:
    """Rotate complex pairs by their physical row and column, respectively."""
    angles = np.repeat(np.array(_CELLS), 2, axis=1) * [1, 0.001, 1, 0.001]

    def rotate(which: str) -> Matrix:
        raw = x @ weights[f"self_attn.{which}_proj.weight"].T
        gain = weights[f"self_attn.{which}_layernorm.weight"]
        heads = _norm(raw.reshape(len(x), -1, 8), gain)
        z = (heads[..., :4] + 1j * heads[..., 4:]) * np.exp(
            1j * angles[:, None]
        )
        return np.concatenate((z.real, z.imag), axis=-1)

    scores = rotate("q") @ rotate("k")[:, 0].T / math.sqrt(8)
    probs = np.exp(scores)
    value = x @ weights["self_attn.v_proj.weight"].T
    output = probs / probs.sum(-1, keepdims=True) @ value
    projection = weights["self_attn.out_proj.weight"]
    return np.asarray(output.reshape(x.shape) @ projection.T)


def _spatial(x: Matrix, weights: dict[str, Matrix]) -> Matrix:
    """Scatter the grouped patches into a zero-framed grid for correlation."""
    projected = x @ weights["conv.in_proj.weight"].T
    before, after, value = projected.reshape(len(x), 3, -1).transpose(1, 0, 2)
    taps = weights["conv.spatial_conv.weight"][:, 0]
    padded = np.zeros((6, 8, x.shape[1]))
    for i, (r, c) in enumerate(_CELLS):
        padded[r + 1, c + 1] = before[i] * value[i]
    mixed = np.stack(
        [
            np.einsum("hwc,chw->c", padded[r : r + 3, c : c + 3], taps)
            for r, c in _CELLS
        ]
    )
    return np.asarray(mixed * after @ weights["conv.out_proj.weight"].T)


def _reference(params: types.Parameters, rgb: Matrix) -> Matrix:
    """Run the 14 layers in release order on one 4-by-6 patch grid."""
    weights = {k: np.asarray(v, np.float64) for k, v in params.items()}
    image = rgb * (2 / 255) - 1
    tiles = np.stack(
        [
            image[16 * r : 16 * r + 16, 16 * c : 16 * c + 16].transpose(2, 0, 1)
            for r, c in _CELLS
        ]
    )
    patches = np.repeat(tiles, 2, axis=1).reshape(len(tiles), -1)
    x = patches @ weights[_TOWER + "patchifier.weight"].T
    x = _norm(x, weights[_TOWER + "embedding_norm.weight"])
    for layer in range(14):
        prefix = f"{_TOWER}layers.{layer}."
        w = {
            k.removeprefix(prefix): v
            for k, v in weights.items()
            if k.startswith(prefix)
        }
        op = _attention if layer in {2, 4, 6, 8, 10, 12} else _spatial
        x += op(_norm(x, w["operator_norm.weight"]), w)
        norm = _norm(x, w["ffn_norm.weight"])
        gate = norm @ w["feed_forward.w1.weight"].T
        up = norm @ w["feed_forward.w3.weight"].T
        x += (up * gate / (1 + np.exp(-gate))) @ w["feed_forward.w2.weight"].T
    merged = (x - x.mean(1, keepdims=True)) / np.sqrt(
        x.var(1, keepdims=True) + 1e-6
    )
    merged *= weights[_MERGER + "layer_norm.weight"]
    merged += weights[_MERGER + "layer_norm.bias"]
    hidden = merged.reshape(6, 64) @ weights[_MERGER + "linear_1.weight"].T
    hidden += weights[_MERGER + "linear_1.bias"]
    gelu = hidden * (1 + np.vectorize(math.erf)(hidden / math.sqrt(2))) / 2
    output = gelu @ weights[_MERGER + "linear_2.weight"].T
    return np.asarray(output + weights[_MERGER + "linear_2.bias"])


def test_frozen_screens() -> None:
    """Check two screens, all layers, both precisions and the gradient cut."""
    rng = np.random.default_rng(9051)
    base = {
        key: jnp.asarray(
            rng.normal(float("norm.weight" in key), 0.09, shape), jnp.float32
        )
        for key, shape in vision.shapes(_TINY).items()
    }
    pixels = rng.integers(256, size=(2, 64, 96, 3), dtype=np.uint8)
    expected = np.stack(
        [_reference(base, p.astype(np.float64)) for p in pixels]
    )
    packed = vision.pack(base | {"other": jnp.zeros(1)})
    assert "other" not in packed
    images = jnp.asarray(pixels)
    encode = jax.jit(lambda w: vision.encode(_TINY, w, images))
    actual = encode(packed)
    assert actual.shape == (2, 6, 9)
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=4e-6)
    reduced = encode({k: v.astype(jnp.bfloat16) for k, v in packed.items()})
    assert reduced.dtype == jnp.bfloat16
    error = np.linalg.norm(np.asarray(reduced, np.float32) - expected)
    assert error < 0.03 * np.linalg.norm(expected)

    def score(bias: jax.Array) -> jax.Array:
        return jnp.sum(encode(packed | {_MERGER + "linear_2.bias": bias}))

    np.testing.assert_array_equal(jax.grad(score)(jnp.ones(9)), np.zeros(9))


def test_vision_inventory_and_input_contract() -> None:
    """Reject incomplete pairs, invalid spatial head sizes and pixel layouts."""
    config = vision.Config()
    shapes = vision.shapes(config)
    assert len(shapes) == 138
    assert sum(map(math.prod, shapes.values())) == 189_380_352
    with pytest.raises(ValueError, match="Incomplete"):
        vision.pack({})
    with pytest.raises(ValueError, match="axial"):
        vision.Config(hidden=96)
    with pytest.raises(ValueError, match="RGB uint8"):
        vision.encode(config, {}, jnp.zeros((1, 64, 96, 3)))
    with pytest.raises(ValueError, match="RGB uint8"):
        vision.encode(config, {}, jnp.zeros((1, 48, 64, 3), jnp.uint8))
