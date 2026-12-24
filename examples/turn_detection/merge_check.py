"""Measure the validation effects of replaying the encoder and merging LoRA."""

import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import compressed
from examples.turn_detection import evaluate
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import text


def _unmerged(
    cfg: text.Config,
    layout: train_model.Template,
    base: types.Parameters,
    factors: types.Parameters,
    batch: types.DeviceBatch,
    *,
    alpha: float,
) -> jax.Array:
    """Feed full BF16 mel replay into separate base and low-rank projections."""
    inputs = audio.audio_features(
        base, batch["audio"], batch["audio_start"], full=True
    )
    return train_model.forward(
        cfg, layout, base, factors, {**batch, "audio": inputs}, alpha=alpha
    )


@jax.jit
def rounding_counts(
    weight: jax.Array, down: jax.Array, up: jax.Array, alpha: float
) -> tuple[jax.Array, jax.Array]:
    """Count nonzero dense corrections that vanish at BF16 storage."""
    delta = jnp.matmul(up, down, precision=jax.lax.Precision.HIGHEST) * (
        alpha / down.shape[-2]
    )
    merged = (weight.astype(jnp.float32) + delta).astype(jnp.bfloat16)
    nonzero = delta != 0
    return jnp.count_nonzero(nonzero), jnp.count_nonzero(
        nonzero & (merged == weight)
    )


def _rounding(
    base: types.Parameters, factors: types.Parameters, alpha: float
) -> dict[str, object]:
    groups = text.pack(text.Config(), factors)
    counts = {}
    changed = lost = 0
    for key, down in groups.items():
        if key.endswith(".lora_A"):
            stem = key.removesuffix(".lora_A")
            total, hidden = rounding_counts(
                base[stem + ".weight"], down, groups[stem + ".lora_B"], alpha
            )
            counts[stem] = {"nonzero": int(total), "rounded_away": int(hidden)}
            changed += int(total)
            lost += int(hidden)
    return {"nonzero": changed, "rounded_away": lost, "tensors": counts}


def _replay(
    model: Path,
    mode: str,
    run: Path,
    records: list[train_data.Window],
    directory: Path,
) -> dict[str, object]:
    cfg, layout, base = train_model.load(model, mode="full")
    factors, alpha = compressed.load_adapter(mode, run)
    for name in tuple(factors):
        if name.startswith(audio.UPPER_PREFIXES):
            base[name] = factors.pop(name).astype(jnp.bfloat16)
    predict = functools.partial(_unmerged, cfg, layout, alpha=alpha)
    evaluator = evaluate.Evaluator(
        jax.jit(predict),
        base,
        train_data.batches(1, 40, 768, mode="full"),
        directory,
    )
    evaluator.score(records, factors, "unmerged")
    return _rounding(base, factors, alpha)


def _log_probs(logits: NDArray[np.float32]) -> NDArray[np.float64]:
    shifted = logits.astype(np.float64)
    shifted -= shifted.max(axis=1, keepdims=True)
    shifted -= np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return shifted


def compare(before: Path, after: Path) -> dict[str, object]:
    """Pair recordings exactly and measure ordinal, class and score changes."""
    with (
        np.load(before, allow_pickle=False) as left,
        np.load(after, allow_pickle=False) as right,
    ):
        for key in (
            "sessions",
            "offsets",
            "playing",
            "teacher_logits",
            "labels",
        ):
            if not np.array_equal(left[key], right[key]):
                raise ValueError(f"Different replay {key}")
        a, b = left["student_logits"], right["student_logits"]
        teacher = left["teacher_logits"].argmax(-1).astype(np.int32)
        starts = np.zeros(len(teacher), np.bool_)
        starts[np.asarray(left["offsets"])[:-1]] = True
        playing = left["playing"]
    first, second = a.argmax(-1).astype(np.int32), b.argmax(-1).astype(np.int32)
    old = evaluate.compare(teacher, first, playing, starts)
    new = evaluate.compare(teacher, second, playing, starts)
    log_p, log_q = _log_probs(a), _log_probs(b)
    return {
        "steps": len(teacher),
        "class_changes": int(np.sum(first != second)),
        "macro_f1_before": old["macro_f1"],
        "macro_f1_after": new["macro_f1"],
        "delta": {
            k: new[k] - v
            for k, v in old.items()
            if k.endswith("/f1") or k in ("macro_f1", "accuracy")
        },
        "mean_kl_nats": float(
            np.mean(np.sum(np.exp(log_p) * (log_p - log_q), axis=-1))
        ),
        "max_logit_abs": float(np.max(np.abs(a - b))),
    }


def check(
    model: Path,
    mode: str,
    run: Path,
    step: int,
    records: list[train_data.Window],
    directory: Path,
) -> None:
    """Keep native, same-input unmerged and merged traces apart."""
    original = run / "evaluations" / f"validation-{step:08d}.npz"
    merged = directory / "validation.npz"
    result = {"native_to_export": compare(original, merged)}
    if mode != "full":
        result["rounding"] = _replay(model, mode, run, records, directory)
        separate = directory / "unmerged.npz"
        result["native_to_replay"] = compare(original, separate)
        result["merge_only"] = compare(separate, merged)
    files.write_json(directory / "merge.json", result)
    print(
        "BF16 replay",
        {key: value for key, value in result.items() if key != "rounding"},
        flush=True,
    )
