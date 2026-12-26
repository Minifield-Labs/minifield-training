"""Turn-model precision exports, adapter merging and INT4 training views."""

from collections.abc import Mapping
import dataclasses
import functools
import hashlib
import json
import math
from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from examples.turn_detection import full_state
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.checkpoints import bundle
from minifield_training.core import json_io
from minifield_training.core import parameters
from minifield_training.kernels import types
from minifield_training.kernels import weight_codes
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import pretrained
from minifield_training.models.d1_omni import text
from minifield_training.optimizers import adafactor

_FORMAT = "minifield.turn-compressed/1"
_MODES = ("bf16", "fp8", "int8", "int4")
_LANGUAGE = "model.language_model."
_PROJECTOR = "model.audio_projector.linear_"
_POINT = "model.audio_encoder.downsample.lin_"


def placement_for(settings: dict[str, object]) -> str:
    """Read the canonical recipe. Original all-projection runs omit the key."""
    if "placement" not in settings:
        return "all"
    value = settings["placement"]
    if not isinstance(value, str) or value not in ("attention", "conv"):
        raise ValueError("Invalid stored LoRA placement")
    return value


def _target(name: str, placement: str) -> bool:
    return text.lora_target(name, placement=placement) or (
        name.startswith(_PROJECTOR) and name.endswith(".weight")
    )


def factor_pairs(
    factors: types.Parameters,
) -> dict[str, tuple[jax.Array, jax.Array]]:
    """Require one A and one B for each adapter stem before use."""
    pairs = {}
    for name, down in factors.items():
        if name.endswith(".lora_A"):
            stem = name.removesuffix(".lora_A")
            up = factors.get(stem + ".lora_B")
            if up is None:
                raise ValueError(f"Missing adapter pair for {stem}")
            pairs[stem] = (down, up)
    if 2 * len(pairs) != len(factors):
        raise ValueError("Unused adapter tensors")
    return pairs


def _matrix(name: str, shape: tuple[int, ...]) -> tuple[int, ...] | None:
    if not name.endswith(".weight") or "norm" in name or len(shape) < 2:
        return None
    if name.startswith(_POINT) and all(d == 1 for d in shape[2:]):
        return shape[:2] if shape[1] % 2 == 0 else None
    if len(shape) == 2 or (
        name.startswith(_LANGUAGE + "groups.") and len(shape) == 3
    ):
        return shape if shape[-1] % 2 == 0 else None
    return None


@functools.partial(jax.jit, static_argnums=(1, 2))
def _effective(matrix: jax.Array, precision: str, ste: bool) -> jax.Array:
    return weight_codes.effective(matrix, precision, ste=ste)


def apply(
    params: types.Parameters,
    precision: str,
    *,
    ste: bool = False,
    skip_lora: bool = False,
    placement: str = "all",
) -> types.Parameters:
    """Decode the selected storage format and optionally defer LoRA targets."""
    if precision not in _MODES:
        raise ValueError("Unknown precision")
    result = {}
    for name, value in params.items():
        weight = value.astype(jnp.bfloat16)
        shape = _matrix(name, value.shape)
        if (
            shape
            and precision != "bf16"
            and not (skip_lora and _target(name, placement))
        ):
            weight = _effective(weight.reshape(shape), precision, ste).reshape(
                value.shape
            )
        result[name] = weight
    return result


def merge(
    base: types.Parameters,
    adapters: types.Parameters,
    alpha: float,
    placement: str = "all",
    *,
    qat: bool = False,
) -> types.Parameters:
    """Merge FP32 LoRA products before a single BF16 cast and optional STE."""
    if any(k.startswith(_LANGUAGE + "groups.") for k in base):
        adapters = text.pack(text.Config(), adapters)
    result = dict(base)
    pairs = factor_pairs(adapters)
    for name, weight in base.items():
        if not _target(name, placement):
            continue
        stem = name.removesuffix(".weight")
        if stem not in pairs:
            raise ValueError(f"Missing adapter pair for {stem}")
        down, up = pairs.pop(stem)
        if (
            down.shape[:-2] != weight.shape[:-2]
            or up.shape[:-2] != weight.shape[:-2]
            or down.shape[-1] != weight.shape[-1]
            or up.shape[-2] != weight.shape[-2]
            or down.shape[-2] != up.shape[-1]
            or down.shape[-2] == 0
        ):
            raise ValueError(f"Incompatible adapter for {name}")
        delta = jnp.matmul(
            up.astype(jnp.float32),
            down.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        merged = (
            weight.astype(jnp.float32) + delta * (alpha / down.shape[-2])
        ).astype(jnp.bfloat16)
        result[name] = _effective(merged, "int4", True) if qat else merged
    if pairs:
        raise ValueError("Unused adapter tensors")
    return result


def load_adapter(mode: str, run: Path) -> tuple[types.Parameters, float]:
    """Verify source, mode and exact FP32 factor and upper-layer inventory."""
    recipe = json_io.object_map(
        json.loads(files.contained_file(run, "run.json").read_bytes())
    )
    if mode not in ("lora", "upper") or recipe["source"] != dataclasses.asdict(
        pretrained.BASE
    ):
        raise ValueError("Wrong mode or d1 source")
    settings = json_io.object_map(recipe["settings"])
    placement = placement_for(settings)
    rank = settings["rank"]
    if (
        recipe["format"] != "minifield.turn-lora/1"
        or settings.get("mode", "lora") != mode
        or (mode == "upper" and placement != "all")
        or not isinstance(rank, int)
        or rank < 1
        or recipe["alpha"] != 2 * rank
    ):
        raise ValueError("Wrong adapter recipe")
    expected: dict[str, tuple[int, ...]] = {}
    for key, shape in (
        text.shapes(text.Config()) | audio.projector_shapes()
    ).items():
        if _target(key, placement):
            stem = key.removesuffix(".weight")
            expected[stem + ".lora_A"] = (rank, shape[1])
            expected[stem + ".lora_B"] = (shape[0], rank)
    upper = audio.upper_shapes() if mode == "upper" else {}
    expected.update(upper)
    inventory = parameters.build_inventory(
        expected,
        format_id="minifield.turn-lora/1",
        decayed_names=frozenset(expected),
        source_dtype="float32",
    )
    metadata, factors = bundle.load(
        run / "adapter",
        expected_files=frozenset(("model.safetensors",)),
        inventory=lambda _: inventory,
    )
    if any(metadata.get(k) != v for k, v in recipe.items()):
        raise ValueError("Adapter metadata differs from training configuration")
    return factors, float(2 * rank)


def load_winner(
    mode: str, run: Path, model: Path
) -> tuple[text.Config, train_model.Template, types.Parameters]:
    """Read a selected run and produce one merged, complete BF16 predictor."""
    raw = files.contained_file(run, "run.json").read_bytes()
    recipe = json_io.object_map(json.loads(raw))
    if mode not in ("lora", "upper", "full") or recipe[
        "source"
    ] != dataclasses.asdict(pretrained.BASE):
        raise ValueError("Invalid mode or d1 source")
    if mode == "full":
        cfg, layout, shapes = train_model.full_template(model)
    else:
        cfg, layout, base = train_model.load(model, mode="full")
    if json_io.canonical(recipe["template"]) != json_io.canonical(
        dataclasses.asdict(layout)
    ) or recipe["states"] != list(train_model.STATES):
        raise ValueError("Selected prompt or state order changed")
    if mode == "full":
        selected = json.loads(
            files.contained_file(run, "selected.json").read_text(
                encoding="utf-8"
            )
        )
        identity = hashlib.sha256(raw).hexdigest()
        step = selected["selected_step"]
        if (
            recipe["format"] != "minifield.turn-full/1"
            or selected["identity"] != identity
            or selected["checkpoint"] != f"checkpoints/step-{step:08d}"
        ):
            raise ValueError("Wrong selected checkpoint")
        weights = full_state.restore(
            run / "checkpoints",
            jax.eval_shape(adafactor.initialize, shapes),
            step,
            identity,
        ).params
    else:
        factors, alpha = load_adapter(mode, run)
        if mode == "upper":
            for name in audio.upper_shapes():
                base[name] = factors.pop(name).astype(jnp.bfloat16)
        placement = placement_for(json_io.object_map(recipe["settings"]))
        weights = merge(base, factors, alpha, placement)
    return cfg, layout, weights


def _layout(
    params: Mapping[str, jax.Array | jax.ShapeDtypeStruct], precision: str
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Derive shard membership and byte counts independently of the archive."""
    if not params or precision not in _MODES:
        raise ValueError("Empty model or unknown precision")
    coverage = dict(
        quantized_tensors=0,
        quantized_parameters=0,
        code_bytes=0,
        scale_bytes=0,
        bf16_tensors=0,
        bf16_parameters=0,
        bf16_bytes=0,
    )
    shards: dict[str, list[str]] = {}
    current: list[str] = []
    size = 0
    for name, w in sorted(params.items()):
        if not current or size + 2 * w.size > 512 * 1024**2:
            current = []
            shards[f"weights-{len(shards):05d}.safetensors"] = current
            size = 0
        current.append(name)
        size += 2 * w.size
        shape = _matrix(name, w.shape)
        if precision != "bf16" and shape:
            coverage["quantized_tensors"] += 1
            coverage["quantized_parameters"] += w.size
            coverage["code_bytes"] += w.size // (
                2 if precision == "int4" else 1
            )
            coverage["scale_bytes"] += (
                4 * w.size // math.gcd(weight_codes.GROUP_SIZE, shape[-1])
            )
        else:
            coverage["bf16_tensors"] += 1
            coverage["bf16_parameters"] += w.size
            coverage["bf16_bytes"] += 2 * w.size
    return shards, coverage


_encode = jax.jit(weight_codes.encode, static_argnums=(1,))
_decode = jax.jit(weight_codes.decode, static_argnums=(2,))


def _write(
    path: Path, params: types.Parameters, names: list[str], precision: str
) -> str:
    arrays = {}
    for name in names:
        weight = params[name].astype(jnp.bfloat16)
        shape = _matrix(name, weight.shape)
        if shape and precision != "bf16":
            codes, scales = _encode(weight.reshape(shape), precision)
            arrays["codes/" + name] = np.asarray(codes, order="C")
            arrays["scales/" + name] = np.asarray(scales, order="C")
        else:
            arrays["bf16/" + name] = np.asarray(weight, order="C")
    if not all(np.isfinite(arr).all() for arr in arrays.values()):
        raise ValueError("Non-finite export tensor")
    save_file(arrays, str(path))
    return json_io.digest_file(path)


def save(
    root: Path,
    params: types.Parameters,
    precision: str,
    metadata: dict[str, object],
) -> None:
    """Atomically publish one inference-only weight archive and checksums."""
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    shards, coverage = _layout(params, precision)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        staged = Path(tmp) / "weights"
        staged.mkdir()
        hashes = {
            key: _write(staged / key, params, names, precision)
            for key, names in shards.items()
        }
        files.write_json(
            staged / "manifest.json",
            {
                "format": _FORMAT,
                "precision": precision,
                "metadata": metadata,
                "group_size": weight_codes.GROUP_SIZE,
                "coverage": coverage,
                "shards": hashes,
            },
        )
        staged.rename(root)


def load(
    root: Path,
    template: Mapping[str, jax.Array | jax.ShapeDtypeStruct],
    precision: str,
) -> types.Parameters:
    """Verify each byte stream and decode the supplied model layout to BF16."""
    path = files.contained_file(root, "manifest.json")
    config = json_io.object_map(json.loads(path.read_bytes()))
    shards, coverage = _layout(template, precision)
    hashes = json_io.object_map(config["shards"])
    if (
        config["format"] != _FORMAT
        or config["precision"] != precision
        or config["group_size"] != weight_codes.GROUP_SIZE
        or config["coverage"] != coverage
        or hashes.keys() != shards.keys()
    ):
        raise ValueError("Inconsistent precision archive")
    paths = files.verify(
        root, [files.FileEntry(k, str(v)) for k, v in hashes.items()]
    )
    params: types.Parameters = {}
    for key, names in shards.items():
        expected: set[str] = set()
        with safe_open(paths[key], framework="flax", backend="pread") as shard:
            for name in names:
                original = template[name].shape
                shape = _matrix(name, original)
                if shape and precision != "bf16":
                    expected.update(("codes/" + name, "scales/" + name))
                    codes = shard.get_tensor("codes/" + name)
                    scales = shard.get_tensor("scales/" + name)
                    cols = shape[-1] // (2 if precision == "int4" else 1)
                    if codes.shape != (*shape[:-1], cols) or np.any(
                        np.asarray(scales) < 0
                    ):
                        raise ValueError(f"Invalid packed matrix {name}")
                    value = _decode(codes, scales, precision).reshape(original)
                else:
                    expected.add("bf16/" + name)
                    value = shard.get_tensor("bf16/" + name)
                if (
                    value.shape != original
                    or value.dtype != jnp.bfloat16
                    or not np.isfinite(np.asarray(value)).all()
                ):
                    raise ValueError(f"Invalid reloaded tensor {name}")
                params[name] = value
            if set(shard.keys()) != expected:
                raise ValueError("Unexpected archive tensors")
    return params
