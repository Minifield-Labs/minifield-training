"""One causal pass from an observed frame and prompt to parallel decisions."""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from examples.skycua import records
from minifield_training.kernels import linear
from minifield_training.kernels import normalization
from minifield_training.kernels import types
from minifield_training.models.d1_omni import pretrained
from minifield_training.models.d1_omni import text
from minifield_training.models.d1_omni import vision
from minifield_training.strategies import pretrained as loading

BACKBONE_PREFIX = "backbone."
CATEGORIES = {
    "action": len(records.ACTIONS),
    "key": len(records.KEYS),
    "direction": len(records.DIRECTIONS),
    "amount": len(records.AMOUNTS),
    "handoff": 2,
}


def validate_canvas(width: int, height: int) -> None:
    """Both D1 interfaces require a whole number of merged image patches."""
    if (
        not 0 < height <= width
        or width % vision.STRIDE
        or height % vision.STRIDE
    ):
        raise ValueError(
            f"Expected landscape dimensions aligned to {vision.STRIDE}"
        )


def is_adapter(name: str) -> bool:
    """Identify the two language factors of a projection."""
    return name.endswith((".lora_A", ".lora_B"))


def split(
    params: types.Parameters,
) -> tuple[types.Parameters, types.Parameters]:
    """Separate learned backbone masters from factors and decision heads."""
    return (
        types.slice_parameters(params, BACKBONE_PREFIX),
        {k: v for k, v in params.items() if not k.startswith(BACKBONE_PREFIX)},
    )


@dataclasses.dataclass(frozen=True)
class Layout:
    """Fixed d1 delimiters in the order they surround pixels and text."""

    prefix: tuple[int, ...]
    between: tuple[int, ...]
    suffix: tuple[int, ...]


def layout(tokenizer: Tokenizer) -> Layout:
    """Use the verified d1 tokenizer for all special tokens."""

    def codes(source: str) -> tuple[int, ...]:
        return tuple(tokenizer.encode(source, add_special_tokens=False).ids)

    return Layout(
        codes("<|startoftext|><|im_start|>user\n<|vision_start|>"),
        codes("<|vision_end|>\n"),
        codes("<|im_end|>\n<|im_start|>assistant\nAction:"),
    )


def load(
    directory: Path, tower: vision.Config
) -> tuple[types.Parameters, types.Parameters]:
    """Admit only the original BF16 vision and language parameters."""
    cfg = text.Config()
    language = text.shapes(cfg)
    weights = loading.load_frozen(
        directory,
        pretrained.BASE,
        language | vision.shapes(tower),
        prefixes=("model.language_model.", *vision.PREFIXES),
    )
    return vision.pack(weights), text.pack(
        cfg, {k: weights[k] for k in language}
    )


def init(
    cfg: text.Config, key: jax.Array, rank: int, depth: int = 256
) -> types.Parameters:
    """Train language LoRA plus dense decision and pointer projections."""
    adapter, heads = jax.random.split(key)
    params = text.init_lora(cfg, adapter, rank)
    sizes = {
        **CATEGORIES,
        "flags": len(records.FLAGS),
        "screen": depth,
        "visual": depth,
        "pointer": 2 * depth,
        "token": depth,
        "copy": 2 * depth,
        "context": depth,
    }
    for i, (name, size) in enumerate(sizes.items()):
        params[name] = jax.random.normal(
            jax.random.fold_in(heads, i), (size, cfg.hidden)
        ) * (cfg.hidden**-0.5)
    params["geometry"] = jax.random.normal(
        jax.random.fold_in(heads, len(sizes)), (8, depth)
    ) * (0.1 * depth**-0.5)
    return params


def _unit(x: jax.Array) -> jax.Array:
    return normalization.rms_norm(x, jnp.ones((), x.dtype), 1e-6)


MATCH_KEYS = ("match.key", "match.value", "match.output")


def init_match(
    cfg: text.Config, key: jax.Array, depth: int = 256
) -> types.Parameters:
    """Extend the trained pointer with an initially zero residual."""
    if depth < 4 or depth % 4:
        raise ValueError("Expected four equal attention heads")
    projection = (
        jax.random.normal(key, (2, depth, cfg.hidden)) * cfg.hidden**-0.5
    )
    return {
        "match.key": projection[0],
        "match.value": projection[1],
        "match.output": jnp.zeros((depth, depth), jnp.float32),
    }


def ablate(params: types.Parameters, condition: str | None) -> types.Parameters:
    """Apply a scoring-only control to an independent view of the weights."""
    if condition is None:
        return params
    replace = {"off": "match.output", "uniform": "match.key"}
    if condition not in replace or not all(k in params for k in MATCH_KEYS):
        raise ValueError(
            "Expected a trained prompt matcher and a known control"
        )
    name = replace[condition]
    return params | {name: jnp.zeros_like(params[name])}


def match_prompt(
    params: types.Parameters,
    patches: jax.Array,
    tokens: jax.Array,
    live: jax.Array,
) -> jax.Array:
    """Let each patch read the visible prompt before comparing cosine scores."""
    if "match.output" not in params:
        return patches
    size = patches.shape[-1] // 4

    def heads(x: jax.Array) -> jax.Array:
        return x.reshape(*x.shape[:2], 4, size).swapaxes(1, 2)

    query = heads(_unit(patches))
    key = heads(linear.full_linear(tokens, params["match.key"]))
    value = heads(linear.full_linear(tokens, params["match.value"]))
    logits = query @ key.swapaxes(-1, -2)
    scores = logits.astype(jnp.float32) * size**-0.5
    weights = jax.nn.softmax(scores, axis=-1, where=live[:, None])
    read = weights.astype(value.dtype) @ value
    read = read.swapaxes(1, 2).reshape(patches.shape)
    return patches + linear.full_linear(read, params["match.output"])


def _pointer(query: jax.Array, keys: jax.Array) -> jax.Array:
    """Return two bounded cosine similarity maps with separate queries."""
    queries = query.reshape(query.shape[0], 2, keys.shape[-1])
    dots = jnp.matmul(_unit(queries), _unit(keys).swapaxes(1, 2))
    return dots.astype(jnp.float32) * (24.0 / keys.shape[-1])


def encode(
    cfg: text.Config,
    frame: Layout,
    base: types.Parameters,
    params: types.Parameters,
    images: jax.Array,
    ids: jax.Array,
    lengths: jax.Array,
    alpha: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Embed the assistant slot immediately after the last real prompt token."""
    batch, length = ids.shape

    def fixed(values: tuple[int, ...]) -> jax.Array:
        return jnp.broadcast_to(
            jnp.asarray(values, jnp.int32), (batch, len(values))
        )

    prompt = jnp.pad(ids, ((0, 0), (0, len(frame.suffix))))
    rows = jnp.arange(batch)
    tail = lengths[:, None] + jnp.arange(len(frame.suffix))
    prompt = prompt.at[rows[:, None], tail].set(fixed(frame.suffix))
    prefix = text.embed(base, fixed(frame.prefix))
    body = text.embed(
        base, jnp.concatenate([fixed(frame.between), prompt], axis=1)
    )
    inputs = jnp.concatenate([prefix, images, body], axis=1)
    states = _unit(text.states(cfg, base, params, inputs, alpha=alpha))
    start = len(frame.prefix)
    image_end = start + images.shape[1]
    first = image_end + len(frame.between)
    slot = states[rows, first + tail[:, -1]]
    return slot, states[:, start:image_end], states[:, first : first + length]


def forward(
    cfg: text.Config,
    frame: Layout,
    base: types.Parameters,
    params: types.Parameters,
    images: jax.Array,
    ids: jax.Array,
    lengths: jax.Array,
    alpha: float,
) -> types.DeviceBatch:
    """Predict labels with no access to gold actions, points or routing."""
    slot, screen, tokens = encode(
        cfg, frame, base, params, images, ids, lengths, alpha
    )

    def project(name: str, x: jax.Array = slot) -> jax.Array:
        return linear.full_linear(x, params[name])

    keys = project("screen", screen) + project("visual", _unit(images))
    context = project("context")[:, None]
    local = jax.nn.silu(keys + context) * jax.nn.sigmoid(context)
    spans = _pointer(project("copy"), project("token", tokens))
    live = jnp.arange(ids.shape[1]) < lengths[:, None, None]
    keys = match_prompt(params, keys, tokens, live)
    scores = {
        name: project(name).astype(jnp.float32)
        for name in (*CATEGORIES, "flags")
    }
    return {
        **scores,
        "slot": slot,
        "patch": _pointer(project("pointer"), keys),
        "geometry": project("geometry", local).astype(jnp.float32),
        "span": jnp.where(live, spans, -1e4),
    }
