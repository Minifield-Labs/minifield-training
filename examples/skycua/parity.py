"""Compare the pinned Torch image processor and projector to FP32 JAX."""

import json
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from minifield_training.core import json_io
from minifield_training.models.d1_omni import pretrained
from minifield_training.models.d1_omni import vision
from minifield_training.strategies import pretrained as loading

_HEIGHT, _WIDTH = 96, 160
_SHAPE = (_HEIGHT * _WIDTH // 1024, 2048)
_MAX_ABS = 2e-3
_RELATIVE_RMS = 1e-4
type Features = dict[str, NDArray[np.float32]]


def assess(reference: Features, actual: Features) -> dict[str, float]:
    """Log both orientations before enforcing the predeclared error bounds."""
    report: dict[str, float] = {}
    failed = []
    for name in ("landscape", "portrait"):
        target = reference[name]
        result = actual[name]
        if target.shape != _SHAPE or result.shape != (1, *_SHAPE):
            raise ValueError(
                f"{name} projected shapes {target.shape} and {result.shape}"
            )
        if target.dtype != np.float32 or result.dtype != np.float32:
            raise ValueError(f"{name} requires FP32 projected features")
        left = target.astype(np.float64).ravel()
        right = result.astype(np.float64).ravel()
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError(f"{name} has nonfinite projected features")
        a, b = float(np.linalg.norm(left)), float(np.linalg.norm(right))
        if not a or not b:
            raise ValueError(f"{name} has zero-norm projected features")
        error = left - right
        peak = float(np.max(np.abs(error)))
        norm = float(np.linalg.norm(error))
        relative = norm / a
        report.update(
            {
                f"{name}_tokens": float(target.shape[0]),
                f"{name}_width": float(target.shape[1]),
                f"{name}_max_abs": peak,
                f"{name}_rms": float(norm / np.sqrt(left.size)),
                f"{name}_relative_rms": relative,
                f"{name}_cosine": float(left @ right / (a * b)),
            }
        )
        if peak > _MAX_ABS or relative > _RELATIVE_RMS:
            failed.append(name)
    print("VISION_PARITY", json_io.canonical(report), flush=True)
    if failed:
        raise ValueError("Vision parity failed for " + ", ".join(failed))
    return report


def compare(model: Any, directory: Path) -> dict[str, float]:
    """Run offline on an admitted FP32 CPU AutoModel before engine fusion."""
    if (
        os.environ.get("JAX_PLATFORMS") != "cpu"
        or jax.default_backend() != "cpu"
    ):
        raise ValueError("Set JAX_PLATFORMS=cpu before starting the probe")
    # Only the isolated reference environment supplies Torch and Transformers 5.
    # pylint: disable-next=import-outside-toplevel
    import torch  # type: ignore[import-not-found]

    # pylint: disable-next=import-outside-toplevel
    from transformers import dynamic_module_utils

    for module in (model.model.vision_tower, model.model.multi_modal_projector):
        if module.training or any(
            p.dtype != torch.float32 or p.device.type != "cpu"
            for p in module.parameters()
        ):
            raise ValueError("Expected CPU evaluation mode with FP32 weights")
    processor_class = dynamic_module_utils.get_class_from_dynamic_module(
        "image_processing_lfm3_vl.Lfm3VlImageProcessor",
        str(directory),
        local_files_only=True,
    )
    config = json.loads(
        (directory / "processor_config.json").read_text(encoding="utf-8")
    )
    processor = processor_class(**config["image_processor"])
    cfg = vision.Config()
    weights = vision.pack(
        loading.load_frozen(
            directory,
            pretrained.BASE,
            vision.shapes(cfg),
            prefixes=vision.PREFIXES,
            dtype=jnp.float32,
        )
    )
    encode = jax.jit(vision.encode, static_argnums=0)
    rgb = np.random.default_rng(193).integers(
        256, size=(_HEIGHT, _WIDTH, 3), dtype=np.uint8
    )
    reference: Features = {}
    actual: Features = {}
    screens = {"landscape": rgb, "portrait": rgb.swapaxes(0, 1).copy()}
    for name, pixels in screens.items():
        with torch.inference_mode():
            batch = processor(
                images=[Image.fromarray(pixels)],
                do_resize=False,
                return_tensors="pt",
            )
            grid = batch["image_grid_thw"]
            h, w = pixels.shape[:2]
            if grid.tolist() != [[1, h // 16, w // 16]]:
                raise ValueError(
                    f"{name} unexpected patch grid {grid.tolist()}"
                )
            projected = model.get_image_features(batch["pixel_values"], grid)
            reference[name] = projected.numpy()
        inputs = jnp.asarray(pixels[None])
        actual[name] = np.asarray(encode(cfg, weights, inputs))
    return assess(reference, actual)
