"""d1-Omni audio tower and projector over complete 80 ms windows."""

import jax
import jax.numpy as jnp

from minifield_training.kernels import bidirectional
from minifield_training.kernels import linear
from minifield_training.kernels import normalization
from minifield_training.kernels import types
from minifield_training.layers import attention
from minifield_training.layers import convolution
from minifield_training.layers import feed_forward
from minifield_training.layers import lora

_ENCODER = "model.audio_encoder."
_PROJECTOR = "model.audio_projector."
_ATTENTION = frozenset((2, 5, 8, 11, 14, 15, 16))
_LAYERS = 17
_WINDOW = 32
_EPS = 1e-5
# JAX 0.7.2 exposes checkpoint through a renamed import.
_checkpoint = jax.checkpoint  # type: ignore[attr-defined]
# Each attention layer adds 31 left tokens and each short conv adds 2.
# One more token covers the downsampler's seven frames to the left.
LEFT_TOKENS = (
    1 + len(_ATTENTION) * (_WINDOW - 1) + (_LAYERS - len(_ATTENTION)) * 2
)


_SPLIT = 15
UPPER_CONTEXT = ((_LAYERS - _SPLIT) * (_WINDOW - 1) + 3) // 4
FULL_CONTEXT = (LEFT_TOKENS + 3) // 4
UPPER_PREFIXES = (
    _ENCODER + "lfm.embedding_norm.",
    *(f"{_ENCODER}lfm.layers.{i}." for i in range(_SPLIT, _LAYERS)),
)


def upper_shapes() -> dict[str, tuple[int, ...]]:
    """Select the final two attention blocks and output RMS norm."""
    return {
        name: shape
        for name, shape in encoder_shapes().items()
        if name.startswith(UPPER_PREFIXES)
    }


def tiny_shapes(*, full: bool) -> dict[str, tuple[int, ...]]:
    """Scale the speech tower to 8 channels for synthetic gradient checks."""
    widths = {256: 1, 4096: 16, 768: 8, 2304: 24, 1792: 16, 384: 4, 96: 4}
    shapes = encoder_shapes() if full else upper_shapes()
    return {
        name: tuple(widths.get(d, d) for d in shape)
        for name, shape in shapes.items()
    }


def projector_shapes(
    audio_width: int = 768, text_width: int = 2048
) -> dict[str, tuple[int, ...]]:
    """Return the checkpoint tensors between the two towers."""
    return {
        _PROJECTOR + "layer_norm.weight": (audio_width,),
        _PROJECTOR + "layer_norm.bias": (audio_width,),
        _PROJECTOR + "linear_1.weight": (text_width, audio_width),
        _PROJECTOR + "linear_1.bias": (text_width,),
        _PROJECTOR + "linear_2.weight": (text_width, text_width),
        _PROJECTOR + "linear_2.bias": (text_width,),
    }


def init_lora(
    weights: types.Parameters, key: jax.Array, *, rank: int = 32
) -> types.Parameters:
    """Initialize low-rank updates only for the two projector matrices."""
    shapes = {
        name: weight.shape
        for name, weight in weights.items()
        if name.startswith(_PROJECTOR + "linear_") and name.endswith(".weight")
    }
    if len(shapes) != 2:
        raise ValueError("Expected both audio projection matrices")
    return lora.init(shapes, key, rank=rank)


def project(
    weights: types.Parameters,
    features: jax.Array,
    adapters: types.Parameters | None = None,
    *,
    alpha: float = 64.0,
) -> jax.Array:
    """Map [..., audio width] to [..., text width] at the base precision."""
    gain = weights[_PROJECTOR + "layer_norm.weight"]
    hidden = bidirectional.layer_norm(
        features.astype(gain.dtype),
        gain,
        weights[_PROJECTOR + "layer_norm.bias"],
    )
    for index in (1, 2):
        prefix = f"{_PROJECTOR}linear_{index}."
        hidden = (
            lora.project(
                hidden, weights, adapters or {}, prefix + "weight", alpha=alpha
            )
            + weights[prefix + "bias"]
        )
        if index == 1:
            hidden = jax.nn.gelu(hidden, approximate=False)
    return hidden


def encoder_shapes() -> dict[str, tuple[int, ...]]:
    """Return the pinned 17-layer LFM2 speech tower's flat tensor inventory."""
    shapes: dict[str, tuple[int, ...]] = {}
    for op in (
        "conv_in",
        "conv_mid",
        "lin_mid",
        "conv_end",
        "lin_end",
        "lin_out",
    ):
        prefix = f"{_ENCODER}downsample.{op}."
        kernel: tuple[int, ...] = (
            (256, 1, 3, 3) if op.startswith("conv") else (256, 256, 1, 1)
        )
        if op == "lin_out":
            kernel = (768, 4096, 1)
        shapes[prefix + "weight"] = kernel
        shapes[prefix + "bias"] = (kernel[0],)
    shapes[_ENCODER + "lfm.embedding_norm.weight"] = (768,)
    for index in range(_LAYERS):
        prefix = f"{_ENCODER}lfm.layers.{index}."
        shapes[prefix + "operator_norm.weight"] = (768,)
        shapes[prefix + "ffn_norm.weight"] = (768,)
        for name in ("w1", "w2", "w3"):
            shapes[prefix + f"feed_forward.{name}.weight"] = (
                (768, 1792) if name == "w2" else (1792, 768)
            )
        if index in _ATTENTION:
            for name in ("q", "k", "v", "out"):
                size = 384 if name in ("k", "v") else 768
                shapes[prefix + f"self_attn.{name}_proj.weight"] = (size, 768)
            for name in ("q", "k"):
                shapes[prefix + f"self_attn.{name}_layernorm.weight"] = (96,)
        else:
            shapes[prefix + "conv.in_proj.weight"] = (2304, 768)
            shapes[prefix + "conv.conv.weight"] = (768, 1, 3)
            shapes[prefix + "conv.out_proj.weight"] = (768, 768)
    return shapes


def downsample(
    weights: types.Parameters, mel: jax.Array, start: jax.Array | None = None
) -> jax.Array:
    """Reduce [batch, 128, 8*tokens] to [batch, tokens, width] without flush."""
    if (
        mel.ndim != 3
        or mel.shape[1] != 128
        or not mel.shape[2]
        or mel.shape[2] % 8
    ):
        raise ValueError(
            "Expected [batch, 128, 8 * tokens] complete mel frames"
        )
    params = types.slice_parameters(weights, _ENCODER + "downsample.")
    hidden = mel[:, None].astype(params["conv_in.weight"].dtype)
    scale = 32
    if start is not None:
        valid = start[:, None] * scale + jnp.arange(hidden.shape[-1]) >= 0
        hidden = jnp.where(valid[:, None, None, :], hidden, 0)
    for op in ("conv_in", "conv_mid", "lin_mid", "conv_end", "lin_end"):
        spatial = op.startswith("conv")
        hidden = (
            jax.lax.conv_general_dilated(
                hidden,
                params[op + ".weight"],
                window_strides=(2, 2) if spatial else (1, 1),
                padding=((1, 1), (1, 1)) if spatial else "VALID",
                feature_group_count=hidden.shape[1] if spatial else 1,
                precision=jax.lax.Precision.HIGHEST,
            )
            + params[op + ".bias"][:, None, None]
        )
        if op in ("conv_in", "lin_mid", "lin_end"):
            hidden = jax.nn.silu(hidden)
        if start is not None:
            # Mask every biased stage. Padding the input alone leaks bias
            # through later strides at the left edge of the recording.
            scale //= 2 if spatial else 1
            valid = start[:, None] * scale + jnp.arange(hidden.shape[-1]) >= 0
            hidden = jnp.where(valid[:, None, None, :], hidden, 0)
    # Keep the released [channel, frequency] flattening order.
    flat = hidden.reshape(hidden.shape[0], -1, hidden.shape[-1]).swapaxes(1, 2)
    return (
        linear.full_linear(flat, params["lin_out.weight"][..., 0])
        + params["lin_out.bias"]
    )


def _layer(
    block: types.Parameters,
    hidden: jax.Array,
    mask: jax.Array,
    positions: jax.Array,
    index: int,
) -> jax.Array:
    """Run one audio operator and its feed-forward residual."""
    ffn = feed_forward.FeedForwardWeights(
        block["ffn_norm.weight"],
        block["feed_forward.w1.weight"],
        block["feed_forward.w3.weight"],
        block["feed_forward.w2.weight"],
    )
    norm = block["operator_norm.weight"]
    if index in _ATTENTION:
        attn = types.slice_parameters(block, "self_attn.")
        hidden = attention.attention_block(
            hidden,
            attention.AttentionWeights(
                norm,
                attn["q_proj.weight"],
                attn["k_proj.weight"],
                attn["v_proj.weight"],
                attn["out_proj.weight"],
                attn["q_layernorm.weight"],
                attn["k_layernorm.weight"],
            ),
            ffn,
            mask,
            head_dim=attn["q_layernorm.weight"].shape[0],
            rope_theta=1_000_000.0,
            eps=_EPS,
            backend="dense",
            window=_WINDOW,
            positions=positions,
        )
    else:
        conv = types.slice_parameters(block, "conv.")
        hidden = convolution.conv_block(
            hidden,
            convolution.ConvWeights(
                norm,
                conv["in_proj.weight"],
                conv["conv.weight"][:, 0],
                conv["out_proj.weight"],
            ),
            ffn,
            mask,
            kernel_size=3,
            eps=_EPS,
        )
    return hidden


_remat_layer = _checkpoint(_layer, static_argnums=(4,))


def _scan_lower(
    weights: types.Parameters, hidden: jax.Array, positions: jax.Array
) -> jax.Array:
    """Scan five distinct conv/conv/attention groups with flat checkpoints."""
    mask = jnp.broadcast_to(positions >= 0, hidden.shape[:2])
    groups = []
    for offset in range(3):
        blocks = [
            types.slice_parameters(weights, f"{_ENCODER}lfm.layers.{i}.")
            for i in range(offset, _SPLIT, 3)
        ]
        groups.append(
            {
                key: jnp.stack([block[key] for block in blocks])
                for key in blocks[0]
            }
        )

    def group(
        x: jax.Array, layers: list[types.Parameters]
    ) -> tuple[jax.Array, None]:
        # Only the operator kind depends on the index. The three kinds
        # repeat in this order for layers 0 through 14.
        for index, block in enumerate(layers):
            x = _layer(block, x, mask, positions, index)
        return x, None

    remat = _checkpoint(group, prevent_cse=False)
    hidden, _ = jax.lax.scan(remat, hidden, groups)
    return hidden


def _layers(
    weights: types.Parameters,
    hidden: jax.Array,
    positions: jax.Array,
    indices: range,
) -> jax.Array:
    mask = jnp.broadcast_to(positions >= 0, hidden.shape[:2])
    for index in indices:
        block = types.slice_parameters(
            weights, f"{_ENCODER}lfm.layers.{index}."
        )
        hidden = _remat_layer(block, hidden, mask, positions, index)
    return hidden


def _finish(
    weights: types.Parameters, hidden: jax.Array, positions: jax.Array
) -> jax.Array:
    hidden = _layers(weights, hidden, positions, range(_SPLIT, _LAYERS))
    return normalization.rms_norm(
        hidden, weights[_ENCODER + "lfm.embedding_norm.weight"], _EPS
    )


def encode_stages(
    weights: types.Parameters, mel: jax.Array, offset: jax.Array | int = 0
) -> tuple[jax.Array, jax.Array]:
    """Return the upper-layer input and final normalized features together."""
    hidden = downsample(weights, mel)
    positions = jnp.arange(hidden.shape[1]) + offset
    lower = _layers(weights, hidden, positions, range(_SPLIT))
    return lower, _finish(weights, lower, positions)


def encode(
    weights: types.Parameters, mel: jax.Array, offset: jax.Array | int = 0
) -> jax.Array:
    """Encode complete mel frames with causal attention and absolute RoPE."""
    return encode_stages(weights, mel, offset)[1]


def audio_features(
    weights: types.Parameters,
    inputs: jax.Array,
    audio_start: jax.Array,
    *,
    full: bool,
    scan: bool = False,
) -> jax.Array:
    """Replay padded windows from either mel frames or layer 15 inputs.

    audio_start counts 320 ms steps including burn-in. Negative positions
    identify left padding. Only post-burn-in outputs reach the projector.
    Full training can scan the first 15 layers to bound compiler work.
    """
    if scan and not full:
        raise ValueError("Scanning requires the full audio encoder")
    context = FULL_CONTEXT if full else UPPER_CONTEXT
    batch, steps = inputs.shape[:2]
    gain = weights[_ENCODER + "lfm.embedding_norm.weight"]
    expected = (32, 128) if full else (4, gain.size)
    if (
        inputs.shape[2:] != expected
        or steps <= context
        or audio_start.shape != (batch,)
    ):
        raise ValueError("Invalid speech windows or signed start offsets")
    positions = 4 * audio_start[:, None] + jnp.arange(4 * steps)
    if full:
        mel = inputs.reshape(batch, steps * 32, 128).transpose(0, 2, 1)
        stem = {
            k: v
            for k, v in weights.items()
            if k.startswith(_ENCODER + "downsample.")
        }
        hidden = _checkpoint(downsample)(stem, mel, audio_start)
        if scan:
            hidden = _scan_lower(weights, hidden, positions)
        else:
            hidden = _layers(weights, hidden, positions, range(_SPLIT))
    else:
        hidden = inputs.reshape(batch, steps * 4, gain.size).astype(gain.dtype)
    final = _finish(weights, hidden, positions)
    return final[:, context * 4 :].reshape(batch, steps - context, 4, gain.size)


def log_mel(waveform: jax.Array, filters: jax.Array) -> jax.Array:
    """Return [128, frames] for complete, uncentered 16 kHz mono windows."""
    if waveform.ndim != 1 or waveform.size < 400 or (waveform.size - 400) % 160:
        raise ValueError(
            "Expected mono samples ending at a complete STFT window"
        )
    if filters.shape != (201, 128):
        raise ValueError("Expected a 201 by 128 Slaney filter bank")
    index = jnp.arange(400)
    starts = jnp.arange(0, waveform.size - 399, 160)
    frames = waveform.astype(jnp.float32)[starts[:, None] + index]
    window = jnp.sin(jnp.pi * index / 400) ** 2
    # CPU batched FFTs can change rounding at vectorized worker boundaries.
    # Fix the per-frame transform there and keep accelerators batched.
    spectrum = jax.lax.platform_dependent(
        frames * window,
        cpu=lambda rows: jax.lax.map(jnp.fft.rfft, rows),
        default=jnp.fft.rfft,
    )
    power = jnp.abs(spectrum) ** 2
    mel = jnp.matmul(
        filters.astype(jnp.float32).T,
        power.T,
        precision=jax.lax.Precision.HIGHEST,
    )
    return (jnp.log10(jnp.maximum(mel, 1e-12)) + 4) / 4
