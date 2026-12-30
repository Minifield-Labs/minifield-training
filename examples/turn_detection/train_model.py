"""Causal playback, audio and answer slots for the turn detection example."""

from collections.abc import Callable
import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import pretrained
from minifield_training.models.d1_omni import text
from minifield_training.objectives import distillation
from minifield_training.strategies import pretrained as loading

STATES = (
    "silent",
    "speaking",
    "third_party",
    "take_turn",
    "acknowledge",
    "eager_end",
    "resumed",
    "confirmed_end",
)
_PROMPT = (
    "<|startoftext|><|im_start|>user\n"
    "Classify each 320 ms microphone interval. "
    "0 means assistant idle, 1 means assistant playing. "
    "Choose at each colon.\n"
    "A. Silence\nB. User speaking\nC. Other speaker\n"
    "D. User takes the turn or interrupts\n"
    "E. Brief acknowledgement\nF. User might be finished\n"
    "G. User resumed\nH. User finished\n"
)


@dataclasses.dataclass(frozen=True)
class Template:
    """All token IDs needed to embed a stream and score its answer slots."""

    prefix: tuple[int, ...]
    playback: tuple[int, int]
    slot: int
    choices: tuple[int, ...]


def template(model_directory: Path) -> Template:
    """Resolve the codebook through the verified d1 tokenizer."""
    tokenizer = Tokenizer.from_file(str(model_directory / "tokenizer.json"))

    def code(symbol: str) -> int:
        ids = tokenizer.encode(symbol, add_special_tokens=False).ids
        if len(ids) != 1:
            raise ValueError(f"Expected one token for {symbol}")
        return int(ids[0])

    return Template(
        tuple(tokenizer.encode(_PROMPT, add_special_tokens=False).ids),
        (code("0"), code("1")),
        code(":"),
        tuple(code(letter) for letter in "ABCDEFGH"),
    )


type Forward = Callable[
    [types.Parameters, types.Parameters, types.DeviceBatch], jax.Array
]


def observations(batch: types.DeviceBatch) -> types.DeviceBatch:
    """Expose only microphone data, playback bits and audio positions."""
    return {
        key: batch[key]
        for key in ("input_ids", "audio", "audio_start")
        if key in batch
    }


def objective(
    predict: Forward,
    balance: tuple[float, ...],
    base: types.Parameters,
    adapters: types.Parameters,
    batch: types.DeviceBatch,
    *,
    label_weight: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Keep labels, teacher logits and target weights out of the forward."""
    target = batch["logits"]
    labels = batch["labels"]
    classes = jnp.where(labels >= 0, labels, jnp.argmax(target, axis=-1))
    weights = jnp.asarray(balance, jnp.float32)[classes] * batch["score"]
    observed = observations(batch)
    return distillation.terms(
        target,
        predict(base, adapters, observed),
        labels,
        weights,
        label_weight=label_weight,
    )


def full_forward(
    cfg: text.Config,
    layout: Template,
    base: types.Parameters,
    weights: types.Parameters,
    batch: types.DeviceBatch,
    *,
    scan: bool = False,
) -> jax.Array:
    """Train the entire speech tower, projector and causal language stack."""
    if base:
        raise ValueError("Full training has no frozen tensors")
    encoded = audio.audio_features(
        weights, batch["audio"], batch["audio_start"], full=True, scan=scan
    )
    return forward(cfg, layout, weights, {}, {**batch, "audio": encoded})


def forward(
    cfg: text.Config,
    layout: Template,
    base: types.Parameters,
    adapters: types.Parameters,
    batch: types.DeviceBatch,
    *,
    alpha: float = 64.0,
    upper: bool = False,
) -> jax.Array:
    """Score one answer per step from playback and four audio frames."""
    playing = batch["input_ids"]
    rows, steps = playing.shape
    prefix = jnp.broadcast_to(
        jnp.asarray(layout.prefix, jnp.int32), (rows, len(layout.prefix))
    )
    marker = jnp.asarray(layout.playback, jnp.int32)[playing]
    fixed = text.embed(
        base,
        jnp.concatenate((prefix, marker, jnp.full((rows, 1), layout.slot)), 1),
    )
    header = fixed[:, : len(layout.prefix)]
    playback = fixed[:, len(layout.prefix) : -1, None]
    slots = jnp.broadcast_to(fixed[:, -1:, None], playback.shape)
    inputs = batch["audio"]
    if upper:
        inputs = audio.audio_features(
            adapters, inputs, batch["audio_start"], full=False
        )
    features = audio.project(base, inputs, adapters, alpha=alpha)
    stream = jnp.concatenate((playback, features, slots), axis=2)
    stride = stream.shape[2]
    embeddings = jnp.concatenate(
        (header, stream.reshape(rows, steps * stride, cfg.hidden)), axis=1
    )
    indexes = len(layout.prefix) + stride * (jnp.arange(steps) + 1) - 1
    return text.logits(
        cfg,
        base,
        adapters,
        embeddings,
        jnp.broadcast_to(indexes, (rows, steps)),
        jnp.asarray(layout.choices, jnp.int32),
        alpha=alpha,
    )


def _inventory(
    cfg: text.Config, mode: str
) -> tuple[dict[str, tuple[int, ...]], tuple[str, ...]]:
    shapes = text.shapes(cfg) | audio.projector_shapes()
    prefixes: tuple[str, ...] = (
        "model.language_model.",
        "model.audio_projector.",
    )
    if mode == "upper":
        shapes.update(audio.upper_shapes())
        prefixes += audio.UPPER_PREFIXES
    elif mode == "full":
        shapes.update(audio.encoder_shapes())
        prefixes += ("model.audio_encoder.",)
    elif mode != "lora":
        raise ValueError(f"Unknown training mode: {mode}")
    return shapes, prefixes


def full_template(
    directory: Path,
) -> tuple[text.Config, Template, dict[str, jax.ShapeDtypeStruct]]:
    """Verify the source and trace the packed layout without retaining it."""
    cfg = text.Config()
    shapes, prefixes = _inventory(cfg, "full")
    loading.load_frozen(
        directory, pretrained.BASE, shapes, prefixes=prefixes, retain=False
    )

    return cfg, template(directory), packed_shapes(cfg)


def packed_shapes(cfg: text.Config) -> dict[str, jax.ShapeDtypeStruct]:
    """Trace the speech and language layout without allocating any weights."""
    shapes, _ = _inventory(cfg, "full")

    def packed() -> types.Parameters:
        flat = {
            name: jnp.empty(shape, jnp.bfloat16)
            for name, shape in shapes.items()
        }
        return text.pack(cfg, flat)

    layout: dict[str, jax.ShapeDtypeStruct] = jax.eval_shape(packed)
    return layout


def load(
    directory: Path, *, mode: str = "lora"
) -> tuple[text.Config, Template, types.Parameters]:
    """Load the checkpoint components required by this training mode."""
    cfg = text.Config()
    shapes, prefixes = _inventory(cfg, mode)
    weights = loading.load_frozen(
        directory, pretrained.BASE, shapes, prefixes=prefixes
    )
    return cfg, template(directory), text.pack(cfg, weights)


def tiny(
    *, mode: str = "lora"
) -> tuple[text.Config, Template, types.Parameters]:
    """Create a deterministic small model with both conv and attention."""
    cfg = text.Config(
        hidden=16,
        heads=4,
        kv_heads=2,
        intermediate=32,
        vocab=64,
        layers=("conv", "full_attention", "sliding_attention"),
        window=4,
        taps=3,
    )
    layout = Template((1, 6, 10), (24, 25), 34, tuple(range(41, 49)))
    shapes = text.shapes(cfg) | audio.projector_shapes(8, cfg.hidden)
    if mode != "lora":
        shapes.update(audio.tiny_shapes(full=mode == "full"))
    rng = np.random.default_rng(52)
    weights = {
        name: jnp.asarray(
            np.ones(shape)
            if "norm.weight" in name
            else rng.normal(scale=0.15, size=shape),
            jnp.bfloat16 if mode == "full" else jnp.float32,
        )
        for name, shape in sorted(shapes.items())
    }
    return cfg, layout, weights
