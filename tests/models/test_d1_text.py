"""Causal d1 text fixtures against an independent FP64 decoder."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

from minifield_training.kernels import types
from minifield_training.models.d1_omni import text

type Matrix = npt.NDArray[np.float64]
_ROOT = "model.language_model."
_TINY = text.Config(
    hidden=8,
    heads=2,
    kv_heads=1,
    intermediate=12,
    vocab=10,
    layers=("conv", "full_attention", "sliding_attention"),
    window=2,
    taps=3,
)


def _fixture(cfg: text.Config = _TINY) -> types.Parameters:
    rng = np.random.default_rng(107)
    return {
        name: jnp.asarray(
            rng.normal(float("norm.weight" in name), 0.24, shape),
            dtype=jnp.float32,
        )
        for name, shape in text.shapes(cfg).items()
    }


def _norm(x: Matrix, gain: Matrix) -> Matrix:
    return np.asarray(
        gain * x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
    )


def _rotation(x: Matrix, sliding: bool) -> Matrix:
    """Rotate the two pairs in each four-channel head as complex values."""
    times = np.arange(len(x))[:, None, None]
    omega = np.array([1.0, 0.01 if sliding else 0.0])
    vector = (x[..., :2] + 1j * x[..., 2:]) * np.exp(1j * times * omega)
    return np.concatenate((vector.real, vector.imag), axis=-1)


def _attention(x: Matrix, w: dict[str, Matrix], sliding: bool) -> Matrix:
    """Compute each token's two heads with one shared key/value head."""

    def qk(name: str) -> Matrix:
        projected = x @ w[f"self_attn.{name}_proj.weight"].T
        return _rotation(
            _norm(
                projected.reshape(len(x), -1, 4),
                w[f"self_attn.{name}_norm.weight"],
            ),
            sliding,
        )

    query, key = qk("q"), qk("k")[:, 0]
    values = x @ w["self_attn.v_proj.weight"].T
    gate = 1 / (1 + np.exp(-x @ w["self_attn.gate_proj.weight"].T))
    y = np.zeros_like(query)
    for t in range(len(x)):
        history = slice(max(t - 1, 0) if sliding else 0, t + 1)
        score = np.exp(query[t] @ key[history].T / 2)
        y[t] = (score / score.sum(-1, keepdims=True) @ values[history]) * gate[
            t, :, None
        ]
    return np.asarray(y.reshape(x.shape) @ w["self_attn.o_proj.weight"].T)


def _reference(weights: types.Parameters) -> Matrix:
    """Read all tokens of a single row, returning all vocabulary logits."""
    base = {k: np.asarray(v, np.float64) for k, v in weights.items()}
    table = base[_ROOT + "embed_tokens.weight"]
    x = table[:5]
    for i in range(3):
        prefix = f"{_ROOT}layers.{i}."
        w = {
            k[len(prefix) :]: v for k, v in base.items() if k.startswith(prefix)
        }
        hidden = _norm(x, w["operator_norm.weight"])
        if i == 0:
            proj = hidden @ w["conv.in_proj.weight"].T
            b, c, v = proj.reshape(len(x), 3, -1).transpose(1, 0, 2)
            taps = w["conv.conv.weight"][:, 0, :]
            mixed = np.stack(
                [
                    np.convolve(column, kernel[::-1])[: len(x)]
                    for column, kernel in zip((b * v).T, taps, strict=True)
                ],
                axis=1,
            )
            out = c * mixed @ w["conv.out_proj.weight"].T
        else:
            out = _attention(hidden, w, i == 2)
        x = x + _norm(out, w["post_operator_norm.weight"])
        hidden = _norm(x, w["ffn_norm.weight"])
        gate = hidden @ w["feed_forward.w1.weight"].T
        up = hidden @ w["feed_forward.w3.weight"].T
        down = gate / (1 + np.exp(-gate)) * up @ w["feed_forward.w2.weight"].T
        x = x + _norm(down, w["post_ffn_norm.weight"])
    return np.asarray(_norm(x, base[_ROOT + "embedding_norm.weight"]) @ table.T)


def test_release_inventory() -> None:
    """Check the pinned header totals without loading the actual model."""
    weights = text.shapes(text.Config())
    assert len(weights) == 286
    assert sum(math.prod(shape) for shape in weights.values()) == 1_728_801_536
    adapter_shapes = jax.eval_shape(
        lambda key: text.init_lora(text.Config(), key), jax.random.key(0)
    )
    assert len(adapter_shapes) == 140
    assert sum(math.prod(a.shape) for a in adapter_shapes.values()) == 9_797_632


def test_causal_selected_logits() -> None:
    """FP32 agrees with NumPy. Future embeddings can't change earlier slots."""
    base = _fixture()
    slots = jnp.array([[2, 4], [0, 2]])
    choices = jnp.array([7, 0, 5])
    ids = jnp.array([[0, 1, 2, 3, 4], [0, 1, 2, 8, 9]])
    expected = _reference(base)
    for dtype in (jnp.float32, jnp.bfloat16):
        weights = {name: v.astype(dtype) for name, v in base.items()}
        hidden = text.embed(weights, ids)
        scores = text.logits(_TINY, weights, {}, hidden, slots, choices)
        assert scores.dtype == jnp.float32
        np.testing.assert_array_equal(scores[0, 0], scores[1, 1])
        if dtype == jnp.float32:
            np.testing.assert_allclose(
                scores[0], expected[[2, 4]][:, [7, 0, 5]], rtol=3e-5, atol=4e-6
            )


def test_bf16_options_keep_sub_ulp_difference() -> None:
    """A BF16 dot would round both tied option scores to exactly 1."""
    cfg = text.Config(
        hidden=4, heads=1, kv_heads=1, intermediate=4, vocab=2, layers=("conv",)
    )
    base = {
        name: jnp.zeros(shape, jnp.bfloat16)
        for name, shape in text.shapes(cfg).items()
    }
    # Zero branches leave the four equal residual channels unchanged.
    base[_ROOT + "embedding_norm.weight"] = jnp.ones(4, jnp.bfloat16)
    base[_ROOT + "embed_tokens.weight"] = jnp.array(
        [[1, 0, 0, 0], [1, 1 / 1024, 0, 0]], jnp.bfloat16
    )
    hidden = jnp.full((1, 1, 4), 256, jnp.bfloat16)
    slots = jnp.array([[0]])
    scores = text.logits(cfg, base, {}, hidden, slots, jnp.arange(2))
    np.testing.assert_array_equal(scores, [[[1.0, 1.0 + 1 / 1024]]])


@pytest.mark.parametrize(
    ("placement", "count"), [("all", 20), ("attention", 16), ("conv", 4)]
)
def test_every_projection_receives_gradients(
    placement: str, count: int
) -> None:
    """The first backward pass updates B and the next reaches both factors."""
    base = _fixture()
    hidden = text.embed(base, jnp.arange(5)[None])
    key = jax.random.key(1)
    adapters = text.init_lora(_TINY, key, rank=2, placement=placement)
    original = text.init_lora(_TINY, key, rank=2)
    for name, value in adapters.items():
        np.testing.assert_array_equal(value, original[name])

    def score(params: types.Parameters) -> jax.Array:
        return text.logits(
            _TINY,
            base,
            params,
            hidden,
            jnp.array([[2, 4]]),
            jnp.array([2, 7]),
            alpha=4.0,
        ).sum()

    assert score(adapters) == score({})
    gradient = jax.jit(jax.grad(score))
    first = gradient(adapters)
    assert len(first) == count
    for name, grad in first.items():
        assert grad.dtype == jnp.float32
        assert bool(jnp.any(grad)) == name.endswith(".lora_B")
    updated = {k: v - 0.001 * first[k] for k, v in adapters.items()}
    for grad in gradient(updated).values():
        assert jnp.isfinite(grad).all() and jnp.any(grad)


def test_packed_release_matches_flat_gradients() -> None:
    """Compare all 24 layers and both adapter factors at tiny channel sizes."""
    cfg = dataclasses.replace(_TINY, layers=text.Config().layers)
    base = _fixture(cfg)
    # Keep 48 random residual branches at the same scale as the input.
    for name in base:
        if ".post_" in name:
            base[name] = base[name] * (0.24 / math.sqrt(2 * len(cfg.layers)))
    packed = text.pack(cfg, base)
    assert sum(v.size for v in packed.values()) == sum(
        v.size for v in base.values()
    )
    adapters = text.init_lora(cfg, jax.random.key(81), rank=2)
    # Nonzero B makes both factors observable on the first backward pass.
    adapters = {k: v + 0.01 for k, v in adapters.items()}
    tokens = jnp.arange(5)[None]

    def score(
        weights: types.Parameters, updates: types.Parameters
    ) -> jax.Array:
        return text.logits(
            cfg,
            weights,
            updates,
            text.embed(weights, tokens),
            jnp.array([[1, 4]]),
            jnp.array([3, 5]),
            alpha=4.0,
        )

    def loss(
        weights: types.Parameters, updates: types.Parameters
    ) -> tuple[jax.Array, jax.Array]:
        scores = score(weights, updates)
        return scores.sum(), scores

    evaluate = jax.jit(jax.grad(loss, argnums=1, has_aux=True))
    expected, reference = evaluate(base, adapters)
    actual, logits = evaluate(packed, adapters)
    np.testing.assert_allclose(logits, reference, rtol=3e-5, atol=4e-6)
    assert actual.keys() == expected.keys() == adapters.keys()
    for name in expected:
        np.testing.assert_allclose(
            actual[name], expected[name], rtol=3e-5, atol=4e-6, err_msg=name
        )
    np.testing.assert_allclose(
        score(packed, {}), score(base, {}), rtol=3e-5, atol=4e-6
    )

    # Also stress the scan with 48 full-strength residual branches. Track
    # the error over all gradients, including values near cancellation.
    stress = _fixture(cfg)
    expected, reference = evaluate(stress, adapters)
    actual, logits = evaluate(text.pack(cfg, stress), adapters)
    np.testing.assert_allclose(logits, reference, rtol=3e-5, atol=4e-6)
    assert actual.keys() == expected.keys() == adapters.keys()

    def flatten(leaves: types.Parameters) -> Matrix:
        return np.concatenate(
            [np.asarray(leaves[k], np.float64).ravel() for k in sorted(leaves)]
        )

    baseline = flatten(expected)
    error = flatten(actual) - baseline
    relative = np.linalg.norm(error) / np.linalg.norm(baseline)
    maximum = np.abs(error).max()
    print(f"stress relative L2={relative:.8g}, max abs={maximum:.8g}")
    assert relative < 3e-5
    assert maximum < 3e-5 * np.abs(baseline).max()
