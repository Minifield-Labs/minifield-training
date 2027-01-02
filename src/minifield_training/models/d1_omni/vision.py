"""d1-Omni image tower and 2-by-2 patch merger."""

from collections.abc import Mapping
import dataclasses

import jax
import jax.numpy as jnp

from minifield_training.kernels import bidirectional
from minifield_training.kernels import linear
from minifield_training.kernels import normalization
from minifield_training.kernels import types
from minifield_training.layers import attention
from minifield_training.layers import feed_forward

_TOWER = "model.vision_tower."
_MERGER = "model.multi_modal_projector."
PREFIXES = (_TOWER, _MERGER)
_LAYERS = _TOWER + "layers."
_GROUPS = _TOWER + "groups."
_PATCH = 16
STRIDE = 2 * _PATCH
_EPS = 1e-5


@dataclasses.dataclass(frozen=True)
class Config:
    """Release widths with smaller dimensions available for CPU fixtures."""

    hidden: int = 1024
    heads: int = 16
    kv_heads: int = 8
    intermediate: int = 2560
    projector: int = 4096
    output: int = 2048
    backend: str = "dense"

    def __post_init__(self) -> None:
        if min(self.hidden, self.heads, self.kv_heads) < 1 or (
            self.hidden % (4 * self.heads) or self.heads % self.kv_heads
        ):
            raise ValueError("Invalid axial attention dimensions")
        if min(self.intermediate, self.projector, self.output) < 1:
            raise ValueError("Invalid vision projection widths")
        if self.backend not in bidirectional.BACKENDS:
            raise ValueError("Unknown vision attention backend")


def shapes(cfg: Config) -> dict[str, tuple[int, ...]]:
    """Map the pinned visual encoder and merger to their HF tensor shapes."""
    width = cfg.hidden
    dim = width // cfg.heads
    result: dict[str, tuple[int, ...]] = {
        _TOWER + "patchifier.weight": (width, 6 * _PATCH**2),
        _TOWER + "embedding_norm.weight": (width,),
        _MERGER + "layer_norm.weight": (width,),
        _MERGER + "layer_norm.bias": (width,),
        _MERGER + "linear_1.weight": (cfg.projector, 4 * width),
        _MERGER + "linear_1.bias": (cfg.projector,),
        _MERGER + "linear_2.weight": (cfg.output, cfg.projector),
        _MERGER + "linear_2.bias": (cfg.output,),
    }
    for i in range(14):
        prefix = f"{_LAYERS}{i}."
        result[prefix + "operator_norm.weight"] = (width,)
        result[prefix + "ffn_norm.weight"] = (width,)
        result[prefix + "feed_forward.w1.weight"] = (cfg.intermediate, width)
        result[prefix + "feed_forward.w2.weight"] = (width, cfg.intermediate)
        result[prefix + "feed_forward.w3.weight"] = (cfg.intermediate, width)
        if i < 2 or i % 2:
            result[prefix + "conv.in_proj.weight"] = (3 * width, width)
            result[prefix + "conv.spatial_conv.weight"] = (width, 1, 3, 3)
            result[prefix + "conv.out_proj.weight"] = (width, width)
        else:
            attn = prefix + "self_attn."
            result[attn + "q_proj.weight"] = (width, width)
            result[attn + "k_proj.weight"] = (cfg.kv_heads * dim, width)
            result[attn + "v_proj.weight"] = (cfg.kv_heads * dim, width)
            result[attn + "out_proj.weight"] = (width, width)
            result[attn + "q_layernorm.weight"] = (dim,)
            result[attn + "k_layernorm.weight"] = (dim,)
    return result


def pack(base: Mapping[str, jax.Array]) -> types.Parameters:
    """Select image tensors and stack the six attention/convolution pairs."""
    grouped = tuple(f"{_LAYERS}{i}." for i in range(2, 14))
    result = {
        name: value
        for name, value in base.items()
        if name.startswith(PREFIXES) and not name.startswith(grouped)
    }
    for offset in (0, 1):
        layers = [
            types.slice_parameters(base, prefix)
            for prefix in grouped[offset::2]
        ]
        if not layers[0] or any(
            layer.keys() != layers[0].keys() for layer in layers
        ):
            raise ValueError("Incomplete d1 vision layers")
        for name in layers[0]:
            result[f"{_GROUPS}{offset}.{name}"] = jnp.stack(
                [layer[name] for layer in layers]
            )
    return result


def _patches(pixels: jax.Array, weight: jax.Array) -> jax.Array:
    """Preserve raster order until the merger, repeating each still twice."""
    batch, height, width, _ = pixels.shape
    rows, cols = height // _PATCH, width // _PATCH
    tiles = pixels.reshape(batch, rows, _PATCH, cols, _PATCH, 3)
    tiles = tiles.transpose(0, 1, 3, 5, 2, 4)
    values = (tiles.astype(jnp.float32) / 127.5 - 1).astype(weight.dtype)
    frames = jnp.broadcast_to(
        values[..., None, :, :], (batch, rows, cols, 3, 2, _PATCH, _PATCH)
    )
    return linear.full_linear(frames.reshape(batch, rows * cols, -1), weight)


def _axial_angles(
    rows: int, cols: int, dim: int
) -> tuple[jax.Array, jax.Array]:
    """Place row and column phases in successive quarters of each head."""
    freq = 1e6 ** (-jnp.arange(dim // 4, dtype=jnp.float32) * 4 / dim)
    index = jnp.arange(rows * cols)
    coords = jnp.stack((index // cols, index % cols), axis=-1)
    phase = (coords[..., None] * freq).reshape(1, rows * cols, 1, dim // 2)
    return jnp.cos(phase), jnp.sin(phase)


def _attend(
    cfg: Config,
    x: jax.Array,
    params: types.Parameters,
    phases: tuple[jax.Array, jax.Array],
) -> jax.Array:
    """Apply full-frame grouped attention independently to each screenshot."""
    weights = attention.AttentionWeights(
        params["operator_norm.weight"],
        params["self_attn.q_proj.weight"],
        params["self_attn.k_proj.weight"],
        params["self_attn.v_proj.weight"],
        params["self_attn.out_proj.weight"],
        params["self_attn.q_layernorm.weight"],
        params["self_attn.k_layernorm.weight"],
    )
    hidden = normalization.rms_norm(x, weights.operator_norm, _EPS)
    query, key, value = attention.project_qkv(
        hidden, weights, head_dim=cfg.hidden // cfg.heads, eps=_EPS
    )

    def rotate(normal: jax.Array) -> jax.Array:
        a, b = jnp.split(normal.astype(jnp.float32), 2, axis=-1)
        cos, sin = phases
        result = jnp.concatenate((a * cos - b * sin, b * cos + a * sin), -1)
        return result.astype(x.dtype)

    attended = bidirectional.attention(
        rotate(query),
        rotate(key),
        value,
        jnp.ones(x.shape[:2], dtype=bool),
        backend=cfg.backend,
    )
    return linear.full_linear(attended.reshape(x.shape), weights.out)


def _convolve(
    x: jax.Array, params: types.Parameters, grid: tuple[int, int]
) -> jax.Array:
    """Mix gated patches by channel with zero padding on all four edges."""
    gates = linear.full_linear(x, params["in_proj.weight"])
    before, after, value = jnp.split(gates, 3, axis=-1)
    filtered = jax.lax.conv_general_dilated(
        (before * value).reshape(x.shape[0], *grid, x.shape[-1]),
        params["spatial_conv.weight"],
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "OIHW", "NHWC"),
        feature_group_count=x.shape[-1],
        precision=jax.lax.Precision.HIGHEST,
    )
    return linear.full_linear(
        after * filtered.reshape(x.shape), params["out_proj.weight"]
    )


def _tower(
    cfg: Config,
    base: types.Parameters,
    hidden: jax.Array,
    grid: tuple[int, int],
) -> jax.Array:
    """Run two initial convolutions followed by six scanned pairs."""
    phases = _axial_angles(*grid, cfg.hidden // cfg.heads)

    def block(x: jax.Array, params: types.Parameters) -> jax.Array:
        if "self_attn.q_proj.weight" in params:
            delta = _attend(cfg, x, params, phases)
        else:
            gain = params["operator_norm.weight"]
            conv = types.slice_parameters(params, "conv.")
            delta = _convolve(normalization.rms_norm(x, gain, _EPS), conv, grid)
        ffn = feed_forward.FeedForwardWeights(
            params["ffn_norm.weight"],
            params["feed_forward.w1.weight"],
            params["feed_forward.w3.weight"],
            params["feed_forward.w2.weight"],
        )
        return feed_forward.swiglu_ffn(x + delta, ffn, _EPS)

    def pair(x: jax.Array, params: types.Parameters) -> tuple[jax.Array, None]:
        first = block(x, types.slice_parameters(params, "0."))
        return block(first, types.slice_parameters(params, "1.")), None

    for i in range(2):
        hidden = block(hidden, types.slice_parameters(base, f"{_LAYERS}{i}."))
    groups = types.slice_parameters(base, _GROUPS)
    checkpoint = jax.checkpoint  # type: ignore[attr-defined]
    hidden, _ = jax.lax.scan(
        checkpoint(pair, prevent_cse=False), hidden, groups
    )
    return hidden


def _merge(
    params: types.Parameters, x: jax.Array, grid: tuple[int, int]
) -> jax.Array:
    """Normalize each patch and project contiguous two-by-two neighborhoods."""
    x = bidirectional.layer_norm(
        x, params["layer_norm.weight"], params["layer_norm.bias"], eps=1e-6
    )
    half_h, half_w = grid[0] // 2, grid[1] // 2
    tiles = x.reshape(x.shape[0], half_h, 2, half_w, 2, -1).swapaxes(2, 3)
    merged = tiles.reshape(x.shape[0], half_h * half_w, 4 * x.shape[-1])
    logits = linear.full_linear(merged, params["linear_1.weight"])
    features = jax.nn.gelu(logits + params["linear_1.bias"], approximate=False)
    return (
        linear.full_linear(features, params["linear_2.weight"])
        + params["linear_2.bias"]
    )


def encode(
    cfg: Config,
    base: types.Parameters,
    pixels: jax.Array,
    *,
    trainable: bool = False,
) -> jax.Array:
    """Map RGB uint8 images to row-major embeddings, frozen by default.

    Resize to [batch, height, width, 3] with height and width multiples of
    32 before calling. The output is [batch, height * width / 1024, output]
    at the checkpoint precision. Call pack once on the admitted base weights.
    """
    if (
        pixels.ndim != 4
        or pixels.shape[-1] != 3
        or pixels.dtype != jnp.uint8
        or min(pixels.shape) < 1
        or pixels.shape[1] % STRIDE
        or pixels.shape[2] % STRIDE
    ):
        raise ValueError("Expected RGB uint8 [batch, 32*h, 32*w, 3] images")
    grid = (pixels.shape[1] // _PATCH, pixels.shape[2] // _PATCH)
    hidden = _patches(pixels, base[_TOWER + "patchifier.weight"])
    hidden = normalization.rms_norm(
        hidden, base[_TOWER + "embedding_norm.weight"], _EPS
    )
    features = _tower(cfg, base, hidden, grid)
    outputs = _merge(types.slice_parameters(base, _MERGER), features, grid)
    return outputs if trainable else jax.lax.stop_gradient(outputs)
