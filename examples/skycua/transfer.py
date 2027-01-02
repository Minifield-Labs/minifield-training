"""Measure the retained D1 box interface with the SkyCUA heads detached."""

import collections
from collections.abc import Mapping
import dataclasses
import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from examples.skycua import persist
from examples.skycua import policy
from minifield_training.core import json_io
from minifield_training.kernels import types
from minifield_training.models.d1_omni import pretrained
from minifield_training.models.d1_omni import text
from minifield_training.models.d1_omni import vision

type Matrix = NDArray[np.float32]


def unpack(
    masters: types.Parameters, cfg: text.Config, tower: vision.Config
) -> dict[str, Matrix]:
    """Run the two release packers over scalar IDs to invert their layouts."""
    language = text.shapes(cfg)
    shapes = language | vision.shapes(tower)
    keys = tuple(shapes)
    ids = {k: jnp.asarray(i) for i, k in enumerate(keys)}
    layout = vision.pack(ids) | text.pack(cfg, {k: ids[k] for k in language})
    if layout.keys() != masters.keys():
        raise ValueError("Unexpected D1 backbone inventory")
    result = {}
    for key, indices in layout.items():
        values = np.asarray(masters[key])
        order = np.asarray(indices)
        for index in np.ndindex(order.shape):
            result[keys[int(order[index])]] = values[index]
    if result.keys() != shapes.keys() or any(
        result[k].shape != v for k, v in shapes.items()
    ):
        raise ValueError("Unexpected unpacked D1 weights")
    return result


@dataclasses.dataclass
class Movement:
    """Track both FP32 updates and changes visible at BF16 precision."""

    elements: int = 0
    changed: int = 0
    visible: int = 0
    reference: float = 0.0
    distance: float = 0.0

    def replace(self, base: Matrix, master: Matrix) -> None:
        """Measure changes in chunks and install the rounded weights."""
        if (
            base.shape != master.shape
            or not base.flags.c_contiguous
            or base.dtype != np.float32
            or master.dtype != np.float32
        ):
            raise ValueError("Expected matching FP32 reference and master")
        block = 1 << 20
        for offset in range(0, base.size, block):
            original = base.reshape(-1)[offset : offset + block]
            learned = master.reshape(-1)[offset : offset + block]
            if not np.isfinite(learned).all():
                raise ValueError("Nonfinite master")
            rounded = learned.astype(jnp.bfloat16).astype(np.float32)
            self.elements += original.size
            self.changed += int(np.count_nonzero(learned != original))
            self.visible += int(np.count_nonzero(rounded != original))
            self.reference += float(np.square(original).sum(dtype=np.float64))
            self.distance += float(
                np.square(learned - original).sum(dtype=np.float64)
            )
            original[:] = rounded

    def result(self) -> dict[str, float | int]:
        """Give the parameter count, changes and relative update norm."""
        return {
            "elements": self.elements,
            "changed": self.changed,
            "visible": self.visible,
            "relative_l2": math.sqrt(self.distance / self.reference),
        }


def fold(
    weights: Mapping[str, Matrix],
    params: types.Parameters,
    rank: int,
    cfg: text.Config,
) -> int:
    """Fold the learned language residual at its trained scale for FP32 D1."""
    done: set[str] = set()
    for name in text.lora_shapes(cfg):
        key = name.removesuffix(".weight")
        down, up = key + ".lora_A", key + ".lora_B"
        a, b = np.asarray(params[down]), np.asarray(params[up])
        target = weights[name]
        rows, cols = target.shape
        if (
            a.shape != (rank, cols)
            or b.shape != (rows, rank)
            or target.dtype != np.float32
        ):
            raise ValueError("Adapter and projection shapes differ")
        target += 2.0 * (b @ a)
        if not np.isfinite(target).all():
            raise ValueError("Nonfinite language residual")
        done.update((down, up))
    if done != {k for k in params if policy.is_adapter(k)}:
        raise ValueError("Unexpected language factors")
    return len(done) // 2


def install(
    weights: Mapping[str, Matrix], snapshot: Path, detach: bool
) -> dict[str, object]:
    """Update an isolated CPU reference in memory before its engine fuses."""
    identity, params = persist.adapter(snapshot)
    masters, heads = policy.split(params)
    if identity["base"] != pretrained.BASE.revision or identity["version"] != 1:
        raise ValueError("Unexpected D1 revision or policy version")
    if bool(masters) != (
        identity.get("continuation", {}).get("mode") == "full"
    ):
        raise ValueError("Backbone and continuation mode disagree")
    if detach and not masters:
        raise ValueError("Detached LoRA already equals the original backbone")
    changes = collections.defaultdict[str, Movement](Movement)
    if masters:
        for k, values in unpack(
            masters, text.Config(), vision.Config()
        ).items():
            group = (
                "embedding"
                if k.endswith(".embed_tokens.weight")
                else k.split(".")[1]
            )
            changes[group].replace(weights[k], values)
    count = (
        0
        if detach
        else fold(weights, heads, identity["recipe"]["rank"], text.Config())
    )
    return {
        "snapshot": snapshot.name,
        "manifest": json_io.digest_file(snapshot / "manifest.json"),
        "folded": count,
        "backbone": {k: v.result() for k, v in changes.items()},
    }
