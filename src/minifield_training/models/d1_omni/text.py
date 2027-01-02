"""Causal d1-Omni language stack with tied option logits and LoRA."""

from collections.abc import Mapping
import dataclasses

import jax
import jax.numpy as jnp

from minifield_training.kernels import attention
from minifield_training.kernels import convolution
from minifield_training.kernels import linear
from minifield_training.kernels import normalization
from minifield_training.kernels import rotary
from minifield_training.kernels import types
from minifield_training.layers import feed_forward
from minifield_training.layers import lora

_PREFIX = "model.language_model."
_GROUPS = _PREFIX + "groups."
_EMBEDDING = _PREFIX + "embed_tokens.weight"
_EPS = 1e-5
_FULL = "full_attention"
_SLIDING = "sliding_attention"


@dataclasses.dataclass(frozen=True)
class Config:
    """Dimensions for the d1-Omni causal text path, with release defaults."""

    hidden: int = 2048
    heads: int = 16
    kv_heads: int = 4
    intermediate: int = 7680
    vocab: int = 128000
    layers: tuple[str, ...] = (
        ("conv", "conv")
        + (_FULL, "conv", _SLIDING, "conv") * 5
        + (_FULL, "conv")
    )
    window: int = 256
    taps: int = 7

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden,
                self.heads,
                self.kv_heads,
                self.intermediate,
                self.vocab,
                self.window,
                self.taps,
            )
            < 1
        ):
            raise ValueError("Positive d1 dimensions required")
        if self.hidden % (4 * self.heads) or self.heads % self.kv_heads:
            raise ValueError("Incompatible d1 head dimensions")
        if not self.layers or set(self.layers) - {"conv", _FULL, _SLIDING}:
            raise ValueError("Invalid d1 layer sequence")

    @property
    def head_dim(self) -> int:
        """Return the number of channels per query and KV head."""
        return self.hidden // self.heads


def shapes(cfg: Config) -> dict[str, tuple[int, ...]]:
    """Return the exact language-model subset of the HF checkpoint."""
    width = cfg.hidden
    kv_width = cfg.kv_heads * cfg.head_dim
    result: dict[str, tuple[int, ...]] = {
        _EMBEDDING: (cfg.vocab, width),
        _PREFIX + "embedding_norm.weight": (width,),
    }
    for index, kind in enumerate(cfg.layers):
        prefix = f"{_PREFIX}layers.{index}."
        block: dict[str, tuple[int, ...]] = {
            "operator_norm.weight": (width,),
            "post_operator_norm.weight": (width,),
            "ffn_norm.weight": (width,),
            "post_ffn_norm.weight": (width,),
            "feed_forward.w1.weight": (cfg.intermediate, width),
            "feed_forward.w3.weight": (cfg.intermediate, width),
            "feed_forward.w2.weight": (width, cfg.intermediate),
        }
        if kind == "conv":
            block["conv.in_proj.weight"] = (3 * width, width)
            block["conv.out_proj.weight"] = (width, width)
            block["conv.conv.weight"] = (width, 1, cfg.taps)
        else:
            block["self_attn.q_proj.weight"] = (width, width)
            block["self_attn.k_proj.weight"] = (kv_width, width)
            block["self_attn.v_proj.weight"] = (kv_width, width)
            block["self_attn.o_proj.weight"] = (width, width)
            block["self_attn.gate_proj.weight"] = (cfg.heads, width)
            block["self_attn.q_norm.weight"] = (cfg.head_dim,)
            block["self_attn.k_norm.weight"] = (cfg.head_dim,)
        result.update({prefix + name: shape for name, shape in block.items()})
    return result


def lora_target(name: str, *, placement: str = "all") -> bool:
    """Select the same projection families in flat and grouped weights."""
    if placement not in ("all", "attention", "conv"):
        raise ValueError(f"Unknown LoRA placement: {placement}")
    if not name.startswith(_PREFIX):
        return False
    if name.endswith((".conv.in_proj.weight", ".conv.out_proj.weight")):
        return placement != "attention"
    return placement != "conv" and name.endswith(
        (
            ".self_attn.q_proj.weight",
            ".self_attn.k_proj.weight",
            ".self_attn.v_proj.weight",
            ".self_attn.o_proj.weight",
        )
    )


def lora_shapes(
    cfg: Config, *, placement: str = "all"
) -> dict[str, tuple[int, ...]]:
    """Return the trainable projection inventory for the given placement."""
    return {
        name: shape
        for name, shape in shapes(cfg).items()
        if lora_target(name, placement=placement)
    }


def init_lora(
    cfg: Config, key: jax.Array, rank: int = 32, *, placement: str = "all"
) -> types.Parameters:
    """Keep each shared matrix's seed fixed across placement ablations."""
    targets = lora_shapes(cfg)
    if placement == "all":
        return lora.init(targets, key, rank)
    selected = {
        name for name in targets if lora_target(name, placement=placement)
    }
    return lora.init(targets, key, rank, selected=selected)


def embed(base: Mapping[str, jax.Array], ids: jax.Array) -> jax.Array:
    """Look up the base token vectors used for text and option codes."""
    return base[_EMBEDDING][ids]


def _attention(
    x: jax.Array,
    weights: types.Parameters,
    adapters: types.Parameters,
    cfg: Config,
    sliding: bool,
    alpha: float,
) -> jax.Array:
    """Apply partial or sliding RoPE and sigmoid-gated grouped attention."""

    def heads(name: str) -> jax.Array:
        result = lora.project(
            x, weights, adapters, f"self_attn.{name}_proj.weight", alpha=alpha
        )
        return result.reshape(*x.shape[:2], -1, cfg.head_dim)

    def rotate(name: str) -> jax.Array:
        norm = weights[f"self_attn.{name}_norm.weight"]
        return rotary.apply_rotary(
            normalization.rms_norm(heads(name), norm, _EPS),
            head_dim=cfg.head_dim,
            rope_theta=10000.0 if sliding else 1000000.0,
            pairs=None if sliding else cfg.head_dim // 4,
            accumulate_fp32=True,
        )

    attended = attention.dense_causal_attention(
        rotate("q"),
        rotate("k"),
        heads("v"),
        jnp.ones(x.shape[:2], dtype=bool),
        window=cfg.window if sliding else None,
    )
    gate = jax.nn.sigmoid(
        linear.full_linear(x, weights["self_attn.gate_proj.weight"])
    )
    return lora.project(
        (attended * gate[..., None]).reshape(x.shape),
        weights,
        adapters,
        "self_attn.o_proj.weight",
        alpha=alpha,
    )


def _block(
    x: jax.Array,
    weights: types.Parameters,
    adapters: types.Parameters,
    cfg: Config,
    kind: str,
    alpha: float,
) -> jax.Array:
    """Normalize each operator on both sides before adding its residual."""
    hidden = normalization.rms_norm(x, weights["operator_norm.weight"], _EPS)
    if kind == "conv":
        projected = lora.project(
            hidden, weights, adapters, "conv.in_proj.weight", alpha=alpha
        )
        b_gate, c_gate, values = jnp.split(projected, 3, axis=-1)
        mixed = convolution.gated_depthwise_convolution(
            b_gate,
            c_gate,
            values,
            weights["conv.conv.weight"][:, 0, :],
            kernel_size=cfg.taps,
        )
        output = lora.project(
            mixed, weights, adapters, "conv.out_proj.weight", alpha=alpha
        )
    else:
        output = _attention(
            hidden, weights, adapters, cfg, kind == _SLIDING, alpha
        )
    x = x + normalization.rms_norm(
        output, weights["post_operator_norm.weight"], _EPS
    )
    return feed_forward.swiglu_ffn(
        x,
        feed_forward.FeedForwardWeights(
            norm=weights["ffn_norm.weight"],
            gate=weights["feed_forward.w1.weight"],
            up=weights["feed_forward.w3.weight"],
            down=weights["feed_forward.w2.weight"],
        ),
        _EPS,
        post_norm=weights["post_ffn_norm.weight"],
    )


def _stack_groups(params: Mapping[str, jax.Array]) -> types.Parameters:
    """Stack matching layer tensors in the five copies of the middle group."""
    groups = {}
    for offset in range(4):
        layers = [
            types.slice_parameters(params, f"{_PREFIX}layers.{index}.")
            for index in range(2 + offset, 22, 4)
        ]
        if any(layer.keys() != layers[0].keys() for layer in layers):
            raise ValueError("Repeated d1 layers require matching tensors")
        for name in layers[0]:
            groups[f"{offset}.{name}"] = jnp.stack(
                [layer[name] for layer in layers]
            )
    return groups


def pack(cfg: Config, base: Mapping[str, jax.Array]) -> types.Parameters:
    """Pack frozen release layers once before compiling the training step."""
    if cfg.layers != Config().layers:
        raise ValueError("Expected d1 release layer order")
    middle = tuple(f"{_PREFIX}layers.{i}." for i in range(2, 22))
    retained = {key: x for key, x in base.items() if not key.startswith(middle)}
    grouped = _stack_groups(base)
    if not grouped:
        raise ValueError("Missing d1 release layers")
    return retained | {_GROUPS + name: x for name, x in grouped.items()}


def _scan(
    hidden: jax.Array,
    groups: types.Parameters,
    adapters: Mapping[str, jax.Array],
    cfg: Config,
    alpha: float,
) -> jax.Array:
    """Replay the same four operators with distinct weights at each depth."""

    def group(
        x: jax.Array, item: tuple[types.Parameters, types.Parameters]
    ) -> tuple[jax.Array, None]:
        weights, updates = item
        for offset, kind in enumerate(cfg.layers[2:6]):
            prefix = f"{offset}."
            x = _block(
                x,
                types.slice_parameters(weights, prefix),
                types.slice_parameters(updates, prefix),
                cfg,
                kind,
                alpha,
            )
        return x, None

    # The forward and backward scans already separate recomputations.
    checkpoint = jax.checkpoint  # type: ignore[attr-defined]
    remat = checkpoint(group, prevent_cse=False)
    hidden, _ = jax.lax.scan(remat, hidden, (groups, _stack_groups(adapters)))
    return hidden


def states(
    cfg: Config,
    base: Mapping[str, jax.Array],
    adapters: Mapping[str, jax.Array],
    embeddings: jax.Array,
    *,
    slots: jax.Array | None = None,
    alpha: float = 64.0,
) -> jax.Array:
    """Return normalized causal features for all positions or selected slots."""
    if embeddings.ndim != 3 or embeddings.shape[-1] != cfg.hidden:
        raise ValueError("Expected [batch, time, hidden] embeddings")
    hidden = embeddings
    remat = jax.checkpoint(  # type: ignore[attr-defined]
        _block, static_argnums=(3, 4)
    )
    groups = types.slice_parameters(base, _GROUPS)
    for index, kind in enumerate(cfg.layers):
        if groups and 2 <= index < 22:
            if index == 2:
                hidden = _scan(hidden, groups, adapters, cfg, alpha)
            continue
        prefix = f"{_PREFIX}layers.{index}."
        hidden = remat(
            hidden,
            types.slice_parameters(base, prefix),
            types.slice_parameters(adapters, prefix),
            cfg,
            kind,
            alpha,
        )
    if slots is not None:
        hidden = hidden[jnp.arange(hidden.shape[0])[:, None], slots]
    return normalization.rms_norm(
        hidden, base[_PREFIX + "embedding_norm.weight"], _EPS
    )


def logits(
    cfg: Config,
    base: Mapping[str, jax.Array],
    adapters: Mapping[str, jax.Array],
    embeddings: jax.Array,
    slots: jax.Array,
    choices: jax.Array,
    *,
    alpha: float = 64.0,
) -> jax.Array:
    """Score selected vocabulary rows at causal slots in a right-padded batch.

    Supply one sequence per row. The caller checks that each [batch, slots]
    index addresses a valid position in [batch, time, hidden] and masks any
    dummy slots in the loss. The result is [batch, slots, choices] in FP32.
    Use an empty adapter mapping to score the original causal backbone.
    """
    if (
        slots.ndim != 2
        or slots.shape[0] != embeddings.shape[0]
        or choices.ndim != 1
    ):
        raise ValueError(
            "Expected [batch, slots] positions and [codes] choices"
        )
    normalized = states(
        cfg, base, adapters, embeddings, slots=slots, alpha=alpha
    )
    return linear.full_linear(
        normalized.astype(jnp.float32), embed(base, choices)
    )
