"""Train on cached audio and export the best validation epoch."""

import argparse
from collections.abc import Callable, Mapping
import dataclasses
import functools
import hashlib
import json
from pathlib import Path

import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np

from examples.turn_detection import evaluate
from examples.turn_detection import exposure
from examples.turn_detection import train_data
from examples.turn_detection import train_full
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.batching import dense
from minifield_training.checkpoints import bundle
from minifield_training.checkpoints import discovery
from minifield_training.checkpoints import training_state
from minifield_training.core import json_io
from minifield_training.core import parameters
from minifield_training.engine import step
from minifield_training.engine import training_run
from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import pretrained
from minifield_training.models.d1_omni import text
from minifield_training.optimizers import adamw
from minifield_training.optimizers import optax_adamw
from minifield_training.optimizers import schedule
from minifield_training.optimizers import state

_FORMAT = "minifield.turn-lora/1"
_PLACEMENTS = ("all", "attention", "conv")


@dataclasses.dataclass(frozen=True)
class Settings:
    """Fixed training choices bound to every checkpoint."""

    rows: int
    rank: int = 32
    steps: int = 32
    context: int = 8
    epochs: int = 3
    seed: int = 43
    learning_rate: float = 1e-4
    microbatches: int = 1
    smoke: bool = False
    select_human: bool = False
    mode: str = "lora"
    placement: str = "all"
    checkpoint_every: int = 250
    rare_extra: float = 0.0

    def __post_init__(self) -> None:
        """Reject invalid trial controls before admitting any checkpoint."""
        if self.placement not in _PLACEMENTS or self.rank < 1:
            raise ValueError("Choose a valid placement and positive rank")
        if not 0 <= self.rare_extra <= 1 or self.checkpoint_every < 1:
            raise ValueError("Invalid rare fraction or checkpoint interval")
        if self.mode != "lora" and (
            self.placement != "all"
            or self.rare_extra
            or self.checkpoint_every != 250
        ):
            raise ValueError("Experiment controls require lora mode")

    def checkpoint_recipe(self) -> dict[str, object]:
        """Omit defaults implied by original turn-lora/1 checkpoints."""
        implicit = {
            "mode": "lora",
            "placement": "all",
            "checkpoint_every": 250,
            "rare_extra": 0.0,
        }
        return {
            name: value
            for name, value in dataclasses.asdict(self).items()
            if name not in implicit or value != implicit[name]
        }

    @property
    def metric(self) -> str:
        """Use independent annotations for selection only by explicit opt-in."""
        return (
            "human_student/macro_f1"
            if self.select_human
            else "agreement/macro_f1"
        )


@dataclasses.dataclass(frozen=True)
class Run:
    """One pinned dataset, base model and adapter training recipe."""

    settings: Settings
    output: Path
    batches: dense.DenseBatchStrategy[train_data.Window]
    records: dict[str, list[train_data.Window]]
    evaluator: evaluate.Evaluator
    update: step.StreamingStep
    initial: types.Parameters
    inventory: parameters.FullParameterInventory
    optimizer_id: str
    identity: dict[str, str]
    metadata: dict[str, object]
    trace: bool = False

    @property
    def epoch_size(self) -> int:
        """Number of committed updates per complete epoch."""
        return self.batches.update_count(self.records["train"])

    def restore(self, path: Path) -> tuple[state.State, training_state.Cursor]:
        """Restore parameters, Adam moments and the update cursor."""
        return training_state.load(
            path,
            self.inventory,
            optimizer_id=self.optimizer_id,
            **self.identity,
        )

    def report(self, values: Mapping[str, object]) -> None:
        """Stream a compact log to the notebook and persistent storage."""
        line = json_io.canonical(values)
        print(line, flush=True)
        with (self.output / "events.jsonl").open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    def score(
        self, name: str, split: str, adapters: types.Parameters
    ) -> dict[str, float]:
        """Persist detailed metrics and emit key results to the console."""
        metrics = self.evaluator.score(self.records[split], adapters, name)
        self.report(
            {
                "evaluation": name,
                **{
                    k: v
                    for k, v in metrics.items()
                    if k.endswith(("/macro_f1", "/accuracy"))
                },
            }
        )
        return metrics


def data_mesh(platform: str, rows: int) -> sharding.Mesh | None:
    """Check the requested devices before loading dataset and model arrays."""
    count = 1 if platform == "gpu" else jax.device_count()
    devices = training_run.require_devices(count, platform)
    if rows % len(devices):
        raise ValueError("Rows must divide evenly across local devices")
    if len(devices) == 1:
        return None
    return sharding.Mesh(np.asarray(devices), ("data",))


def _metadata(
    settings: Settings,
    layout: train_model.Template,
    balance: tuple[float, ...],
    digest: str,
    optimizer_id: str,
) -> dict[str, object]:
    return {
        "format": _FORMAT,
        "settings": settings.checkpoint_recipe(),
        "template": dataclasses.asdict(layout),
        "alpha": 2 * settings.rank,
        "states": train_model.STATES,
        "class_weights": balance,
        "data_sha256": digest,
        "source": "synthetic-v1"
        if settings.smoke
        else dataclasses.asdict(pretrained.BASE),
        "optimizer_id": optimizer_id,
    }


def prepare(
    settings: Settings,
    output: Path,
    platform: str,
    *,
    model: Path | None = None,
    data: Path | None = None,
) -> Run:
    """Bind the same training code to a tiny fixture or verified real model."""
    if settings.mode not in ("lora", "upper"):
        raise ValueError("Expected an adapter training mode")
    mesh = data_mesh(platform, settings.rows)
    if settings.smoke:
        if settings.select_human:
            raise ValueError("Synthetic fixtures have no human annotations")
        cfg, layout, base = train_model.tiny(mode=settings.mode)
        records = train_data.tiny(settings.rows, mode=settings.mode)
        digest = hashlib.sha256(b"synthetic-turn-v1").hexdigest()
    else:
        if model is None or data is None:
            raise ValueError("Training requires model and data paths")
        records, digest = train_data.read(
            data, settings.steps, settings.context, mode=settings.mode
        )
        if settings.select_human and not any(
            np.any(row.labels >= 0) for row in records["validation"]
        ):
            raise ValueError("Human selection requires validation annotations")
        cfg, layout, base = train_model.load(model, mode=settings.mode)
    predict = functools.partial(
        train_model.forward,
        cfg,
        layout,
        alpha=2.0 * settings.rank,
        upper=settings.mode == "upper",
    )
    return bind(
        settings, output, mesh, cfg, layout, base, records, digest, predict
    )


def bind(
    settings: Settings,
    output: Path,
    mesh: sharding.Mesh | None,
    cfg: text.Config,
    layout: train_model.Template,
    base: types.Parameters,
    records: dict[str, list[train_data.Window]],
    digest: str,
    predict: train_model.Forward,
    *,
    source: dict[str, object] | None = None,
) -> Run:
    """Bind a fixed forward and weight source to the shared LoRA schedule."""
    batches = train_data.batches(
        settings.rows,
        settings.steps + settings.context,
        8 if settings.smoke else 768,
        settings.microbatches,
        mode=settings.mode,
    )
    balance = train_data.balancing(records["train"])
    sampling = None
    if settings.rare_extra:
        rows_with_extras, sampling = exposure.select(
            records["train"], settings.rare_extra, settings.seed
        )
        records = {**records, "train": rows_with_extras}
    total = batches.update_count(records["train"]) * settings.epochs
    rates = schedule.WarmupCosine(int(total * 0.03), total)
    optimizer = adamw.AdamWConfig(settings.learning_rate)
    optimizer_id = optax_adamw.implementation_identity(optimizer, rates)
    metadata = _metadata(settings, layout, balance, digest, optimizer_id)
    if sampling is not None:
        metadata["exposure_sha256"] = json_io.digest(sampling)
    if source is not None:
        metadata["source"] = source
    encoded = json_io.canonical(metadata)
    output.mkdir(parents=True, exist_ok=True)
    description = output / "run.json"
    if description.exists():
        if description.read_text(encoding="utf-8") != encoded:
            raise ValueError("Run settings, source or data changed")
    else:
        files.write_json(description, metadata)
    if sampling is not None:
        path = output / "exposure.json"
        if path.exists():
            if path.read_text(encoding="utf-8") != json_io.canonical(sampling):
                raise ValueError("Training window draws changed")
        else:
            files.write_json(path, sampling)
    text_key, audio_key = jax.random.split(jax.random.key(settings.seed))
    initial = text.init_lora(
        cfg, text_key, settings.rank, placement=settings.placement
    ) | audio.init_lora(base, audio_key, rank=settings.rank)
    if settings.mode == "upper":
        for name in tuple(base):
            if name.startswith(audio.UPPER_PREFIXES):
                initial[name] = base.pop(name).astype(jnp.float32)
    inventory = parameters.build_inventory(
        {key: value.shape for key, value in initial.items()},
        format_id=_FORMAT,
        decayed_names=frozenset(initial),
        source_dtype="float32",
    )
    if mesh is None:
        evaluate_rows = jax.jit(predict)
    else:
        # JAX 0.7.2's PartitionSpec constructor lacks type annotations.
        spec = sharding.PartitionSpec()  # type: ignore[no-untyped-call]
        split = sharding.PartitionSpec("data")  # type: ignore[no-untyped-call]
        replicated = sharding.NamedSharding(mesh, spec)
        rows = sharding.NamedSharding(mesh, split)
        base = jax.device_put(base, replicated)
        evaluate_rows = jax.jit(
            predict,
            in_shardings=(replicated, replicated, rows),
            out_shardings=rows,
        )
    update = step.make_streaming_adapter_step(
        base,
        functools.partial(train_model.objective, predict, balance),
        inventory,
        optimizer,
        mesh=mesh,
        transaction=functools.partial(
            optax_adamw.make_transaction, schedule=rates
        ),
    )
    evaluator = evaluate.Evaluator(
        evaluate_rows,
        base,
        dataclasses.replace(
            batches, shape=dataclasses.replace(batches.shape, microbatches=1)
        ),
        output / "evaluations",
        synthetic=settings.smoke,
    )
    run = Run(
        settings,
        output,
        batches,
        records,
        evaluator,
        update,
        initial,
        inventory,
        optimizer_id,
        {
            "run_id": _FORMAT,
            "source_id": hashlib.sha256(encoded.encode()).hexdigest(),
            "data_sha256": digest,
        },
        metadata,
    )
    if sampling is not None:
        run.report({k: v for k, v in sampling.items() if k != "draws"})
    return run


def _memory_reporter(run: Run, completed: int) -> Callable[[str], None]:
    """Record per-device allocator counters after synchronized phases."""

    def report(phase: str) -> None:
        nonlocal completed
        for device in jax.local_devices():
            run.report(
                {
                    "phase": phase,
                    "update": completed + 1,
                    **train_full.device_memory(device),
                }
            )
        if phase == "optimizer.end":
            completed += 1

    return report


def _advance(
    run: Run,
    current: state.State,
    cursor: training_state.Cursor,
    updates: int,
) -> tuple[state.State, training_state.Cursor]:
    update = run.update
    if run.trace:
        update = dataclasses.replace(
            update, report_phase=_memory_reporter(run, cursor.next_batch)
        )
    return training_run.run(
        run.records["train"],
        current,
        update,
        run.inventory,
        training_run.RunConfig(
            run.settings.seed,
            checkpoint_every=run.settings.checkpoint_every,
            report_every=1 if run.settings.smoke else 10,
            max_steps=updates,
            keep_checkpoints=None,
        ),
        checkpoint_root=run.output / "checkpoints",
        optimizer_id=run.optimizer_id,
        cursor=cursor,
        report=run.report,
        batch_strategy=run.batches,
        strict_compiles=True,
    )


def _export(run: Run, best: int, test: bool) -> Path:
    """Export the chosen adapter and verify every restored tensor."""
    current, cursor = run.restore(
        run.output / "checkpoints" / f"step-{best:08d}"
    )
    if cursor.next_batch != best:
        raise ValueError("Selected checkpoint cursor mismatch")
    directory = run.output / "adapter"
    metadata = {**run.metadata, "step": best}
    if not directory.exists():
        bundle.save(
            directory,
            current["params"],
            run.inventory,
            metadata=metadata,
            assets={},
            source_model="synthetic"
            if run.settings.smoke
            else pretrained.BASE.model_id,
            source_revision="v1"
            if run.settings.smoke
            else pretrained.BASE.revision,
        )

    def admit(config: dict[str, object]) -> parameters.FullParameterInventory:
        expected = {**metadata, "files": config["files"]}
        if json_io.canonical(config) != json_io.canonical(expected):
            raise ValueError("Adapter metadata mismatch for selected step")
        return run.inventory

    _, restored = bundle.load(
        directory,
        inventory=admit,
        expected_files=frozenset(("model.safetensors",)),
    )
    for key, value in restored.items():
        np.testing.assert_array_equal(value, current["params"][key])
    if test or run.settings.smoke:
        run.score("base-test", "test", run.initial)
        run.score("adapted-test", "test", restored)
    run.report({"adapter": str(directory), "selected_step": float(best)})
    return directory


def train(
    run: Run, max_steps: int | None = None, *, test: bool = False
) -> Path | None:
    """Resume the planned schedule; cap only this invocation if requested."""
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    latest = discovery.latest_checkpoint(
        run.output / "checkpoints", reject_mismatched=True, **run.identity
    )
    if latest is None:
        initial = {key: value.copy() for key, value in run.initial.items()}
        current = adamw.initialize_state(initial, run.inventory)
        cursor = training_state.Cursor(next_batch=0, **run.identity)
    else:
        current, cursor = run.restore(latest)
    run.report(
        {
            "device_count": float(jax.device_count()),
            "device_kind": jax.devices()[0].device_kind,
            "selection_metric": run.settings.metric,
            "trainable": float(run.inventory.trainable_parameter_count),
            "next_update": float(cursor.next_batch),
            "epoch_size": float(run.epoch_size),
        }
    )
    stop = run.settings.epochs * run.epoch_size
    if max_steps is not None:
        stop = min(stop, cursor.next_batch + max_steps)
    scores: dict[int, float] = {}
    for epoch in range(1, run.settings.epochs + 1):
        target = epoch * run.epoch_size
        if cursor.next_batch < target:
            steps = min(stop, target) - cursor.next_batch
            if steps < 1:
                return None
            current, cursor = _advance(run, current, cursor, steps)
        if cursor.next_batch < target:
            return None
        if not (run.evaluator.directory / "base-validation.json").exists():
            run.score("base-validation", "validation", run.initial)
        name = f"validation-{target:08d}"
        path = run.evaluator.directory / f"{name}.json"
        if path.exists():
            metrics = json.loads(path.read_text(encoding="utf-8"))
        else:
            if cursor.next_batch != target:
                raise ValueError("Missing validation for a previous epoch")
            metrics = run.score(name, "validation", current["params"])
        scores[target] = metrics[run.settings.metric]
        best = max(scores, key=scores.__getitem__)
        if target - best >= 2 * run.epoch_size:
            break
    return _export(run, best, test)


def main() -> None:
    """Run the correctness fixture or a full adapter experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--trace-phases", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--select-human", action="store_true")
    parser.add_argument(
        "--platform", choices=("cpu", "tpu", "gpu"), default="cpu"
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--placement", choices=_PLACEMENTS)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--block-mib", type=int)
    parser.add_argument("--rare-extra", type=float)
    parser.add_argument(
        "--mode", choices=("lora", "upper", "full"), default="lora"
    )
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--microbatches", type=int, default=1)
    args = parser.parse_args()
    if args.mode != "lora" and any(
        v is not None for v in (args.placement, args.rare_extra)
    ):
        parser.error("Experiment controls require lora mode")
    if args.block_mib is not None and (
        args.mode != "full" or args.block_mib < 1 or args.smoke
    ):
        parser.error(
            "--block-mib requires a positive size and a full mel cache"
        )
    if args.mode == "upper" and args.checkpoint_every is not None:
        parser.error("Checkpoint interval requires lora or full mode")
    if args.checkpoint_every is not None and args.checkpoint_every < 1:
        parser.error("Choose a positive checkpoint interval")
    if args.rare_extra is not None and not 0 <= args.rare_extra <= 1:
        parser.error("Choose a rare fraction in [0, 1]")
    rows = args.rows or jax.device_count()
    rates = {"lora": 1e-4, "upper": 3e-5, "full": 1e-5}
    rate = (
        rates[args.mode] if args.learning_rate is None else args.learning_rate
    )
    if not np.isfinite(rate) or rate <= 0:
        parser.error("Choose a finite positive learning rate")
    if args.mode == "full":
        if args.microbatches != 1:
            parser.error("Full training requires one microbatch")
        if not args.smoke and (args.model is None or args.data is None):
            parser.error("Training requires model and data paths")
        train_full.run(
            model=args.model,
            data=args.data,
            output=args.output,
            steps=3 if args.smoke else 32,
            context=1 if args.smoke else 8,
            rows=rows,
            epochs=1 if args.smoke else args.epochs,
            learning_rate=rate,
            max_steps=args.max_steps,
            test=args.test,
            select_human=args.select_human,
            platform=args.platform,
            smoke=args.smoke,
            trace_phases=args.trace_phases,
            block_mib=args.block_mib,
            checkpoint_every=args.checkpoint_every,
        )
        return
    if args.smoke:
        settings = Settings(
            rows,
            rank=2,
            steps=3,
            context=1,
            epochs=1,
            smoke=True,
            select_human=args.select_human,
            mode=args.mode,
            learning_rate=rate,
        )
    else:
        settings = Settings(
            rows,
            rank=args.rank,
            epochs=args.epochs,
            microbatches=args.microbatches,
            select_human=args.select_human,
            mode=args.mode,
            learning_rate=rate,
        )
    settings = dataclasses.replace(
        settings,
        placement=args.placement or "all",
        rare_extra=args.rare_extra or 0.0,
        checkpoint_every=args.checkpoint_every or 250,
    )
    run = prepare(
        settings, args.output, args.platform, model=args.model, data=args.data
    )
    train(
        dataclasses.replace(run, trace=args.trace_phases),
        args.max_steps,
        test=args.test,
    )


if __name__ == "__main__":
    main()
