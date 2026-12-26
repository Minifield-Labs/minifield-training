"""Quantization-aware rank-32 correction of the selected BF16 model."""

import dataclasses
import functools
from pathlib import Path

import jax

from examples.turn_detection import compressed
from examples.turn_detection import train
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.checkpoints import bundle
from minifield_training.kernels import types
from minifield_training.models.d1_omni import text


def forward(
    cfg: text.Config,
    layout: train_model.Template,
    base: types.Parameters,
    adapters: types.Parameters,
    batch: types.DeviceBatch,
    *,
    alpha: float,
) -> jax.Array:
    """Quantize the effective dense matrices on every adapter update."""
    effective = compressed.merge(base, adapters, alpha, qat=True)
    return train_model.full_forward(cfg, layout, {}, effective, batch)


def _phase(name: str) -> None:
    stats = jax.devices()[0].memory_stats() or {}
    print(
        name,
        {
            k: stats[k]
            for k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit")
            if k in stats
        },
        flush=True,
    )


def fit(
    cfg: text.Config,
    layout: train_model.Template,
    prepared: types.Parameters,
    records: dict[str, list[train_data.Window]],
    output: Path,
    source: dict[str, object],
    digest: str,
    *,
    platform: str,
    max_steps: int | None = None,
    trace_phases: bool = False,
    smoke: bool = False,
) -> types.Parameters | None:
    """Fit a low-rank residual with INT4 in the forward pass."""
    settings = train.Settings(
        rows=1,
        steps=3 if smoke else 32,
        context=1 if smoke else 8,
        epochs=1,
        mode="full",
        learning_rate=3e-5,
        smoke=smoke,
    )
    predict = functools.partial(forward, cfg, layout, alpha=2.0 * settings.rank)
    run = train.bind(
        settings,
        output,
        train.data_mesh(platform, settings.rows),
        cfg,
        layout,
        prepared,
        records,
        digest,
        predict,
        source=source,
    )
    if trace_phases:
        run = dataclasses.replace(
            run,
            update=dataclasses.replace(run.update, report_phase=_phase),
        )
    directory = train.train(run, max_steps)
    if directory is None:
        return None
    return bundle.load_parameters(
        directory,
        run.inventory,
        expected_files=frozenset(("model.safetensors",)),
    )
