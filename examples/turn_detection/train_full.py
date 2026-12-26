"""One-device whole-model turn distillation with resumable BF16 updates."""

from collections.abc import Generator
import contextlib
import dataclasses
import functools
import hashlib
import json
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from examples.turn_detection import evaluate
from examples.turn_detection import full_blocks
from examples.turn_detection import full_gradient
from examples.turn_detection import full_state
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.batching import contracts
from minifield_training.core import json_io
from minifield_training.engine import training_run
from minifield_training.kernels import types
from minifield_training.models.d1_omni import pretrained
from minifield_training.optimizers import adafactor
from minifield_training.optimizers import schedule


@dataclasses.dataclass(frozen=True)
class _Plan:
    """Fixed model, data and optimizer settings for one full run."""

    output: Path
    identity: str
    records: dict[str, list[train_data.Window]]
    evaluator: evaluate.Evaluator
    gradient: full_gradient.Gradient
    epochs: int
    learning_rate: float
    seed: int
    metric: str
    trace: bool
    blocks: full_blocks.Training | None
    checkpoint_every: int | None

    @property
    def root(self) -> Path:
        return self.output / "checkpoints"

    @property
    def size(self) -> int:
        if self.blocks is not None:
            return math.ceil(
                self.blocks.windows / self.evaluator.batches.shape.capacity
            )
        return self.evaluator.batches.update_count(self.records["train"])

    def updates(
        self, step: int, end: int
    ) -> Generator[contracts.PhysicalUpdate, None, None]:
        """Stream updates from the current epoch cursor."""
        epoch, start = divmod(step, self.size)
        strategy = self.evaluator.batches
        seed = self.seed + epoch
        if self.blocks is not None:
            yield from self.blocks.updates(
                strategy, seed, start, end_update=start + end - step
            )
        else:
            yield from strategy.iter_updates(
                self.records["train"], seed=seed, start_update=start
            )

    def save(self, state: adafactor.State, step: int) -> None:
        path = full_state.save(self.root, state, step, self.identity)
        self.report(checkpoint=str(path))

    def report(self, **values: object) -> None:
        line = json_io.canonical(values)
        print(line, flush=True)
        with (self.output / "events.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(line + "\n")

    def score(self, params: types.Parameters, name: str, split: str) -> float:
        metrics = self.evaluator.score(self.records[split], params, name)
        self.report(
            evaluation=name,
            **{
                key: value
                for key, value in metrics.items()
                if key.endswith(("/macro_f1", "/accuracy"))
            },
        )
        return metrics[self.metric]


def _wait(*groups: types.Parameters) -> None:
    """Synchronize traced phases without copying tensors to the host."""
    for group in groups:
        for array in group.values():
            array.block_until_ready()


def device_memory(device: jax.Device) -> dict[str, object]:
    """Report allocator counters when available on this backend."""
    try:
        stats = device.memory_stats() or {}
    except (AttributeError, NotImplementedError, RuntimeError):
        stats = {}
    return {
        "device": device.id,
        "device_kind": device.device_kind,
        "bytes_in_use": stats.get("bytes_in_use"),
        "peak_bytes_in_use": stats.get("peak_bytes_in_use"),
        "bytes_limit": stats.get("bytes_limit"),
    }


def _advance(
    plan: _Plan, state: adafactor.State, step: int, end: int
) -> adafactor.State:
    total = plan.epochs * plan.size
    rates = schedule.WarmupCosine(int(0.03 * total), total)
    start_step = step
    elapsed = 0.0
    with contextlib.closing(plan.updates(step, end)) as batches:
        for update in batches:
            timings: dict[str, float] = {}
            batch = {k: v[0] for k, v in update.microbatches.items()}
            if plan.trace:
                plan.report(step=step, phase="gradient")
            started = time.perf_counter()
            loss, gradients = plan.gradient(state.params, batch)
            value = float(loss)
            if not np.isfinite(value):
                raise FloatingPointError("Non-finite full-model loss")
            if plan.trace:
                _wait(gradients)
                timings["gradient_seconds"] = time.perf_counter() - started
                plan.report(step=step, phase="optimizer")
                started = time.perf_counter()
            rate = rates.factor(jnp.asarray(step)) * plan.learning_rate
            state = adafactor.advance(
                state, gradients, step, rate, plan.seed, consume_gradients=True
            )
            del gradients, batch, update
            if plan.trace:
                _wait(*state)
                timings["optimizer_seconds"] = time.perf_counter() - started
                elapsed += sum(timings.values())
            else:
                elapsed += time.perf_counter() - started
            step += 1
            if plan.trace or step % 10 == 0 or step == end:
                plan.report(
                    step=step,
                    loss=value,
                    learning_rate=float(rate),
                    updates_per_second=(step - start_step) / elapsed,
                    **timings,
                    **(
                        device_memory(jax.local_devices()[0])
                        if plan.trace
                        else {}
                    ),
                )
            if step == end:
                break
            if plan.checkpoint_every and step % plan.checkpoint_every == 0:
                plan.save(state, step)
    if step != end:
        raise RuntimeError("Missing batches in full training epoch")
    plan.save(state, step)
    return state


def _fit(
    plan: _Plan, state: adafactor.State, step: int, max_steps: int | None
) -> int | None:
    stop = plan.epochs * plan.size
    if step > stop:
        raise ValueError("Checkpoint cursor exceeds the schedule")
    if max_steps is not None:
        stop = min(stop, step + max_steps)
    plan.report(
        next_update=step,
        epoch_size=plan.size,
        trainable=sum(x.size for x in state.params.values()),
        device_count=jax.device_count(),
        device_kind=jax.devices()[0].device_kind,
        selection_metric=plan.metric,
    )
    scores = {}
    for epoch in range(1, plan.epochs + 1):
        target = epoch * plan.size
        if step < target:
            if step == stop:
                return None
            end = min(stop, target)
            state = _advance(plan, state, step, end)
            step = end
            if step < target:
                return None
        name = f"validation-{target:08d}"
        path = plan.evaluator.directory / f"{name}.json"
        if path.exists():
            scores[target] = float(
                json.loads(path.read_text(encoding="utf-8"))[plan.metric]
            )
        elif step == target:
            scores[target] = plan.score(state.params, name, "validation")
        else:
            raise ValueError("Missing previous validation")
        best = max(scores, key=scores.__getitem__)
        if target - best >= plan.size * 2:
            break
    return best


def _bind(output: Path, metadata: dict[str, object]) -> str:
    output.mkdir(parents=True, exist_ok=True)
    config = output / "run.json"
    encoded = json_io.canonical(metadata)
    if config.exists():
        if config.read_text(encoding="utf-8") != encoded:
            raise ValueError("Run settings, source or data changed")
    else:
        files.write_json(config, metadata)
    return hashlib.sha256(encoded.encode()).hexdigest()


def native_receipt(output: Path, step: int) -> dict[str, str]:
    """Bind a scanned test replay to its exact selected checkpoint and run."""
    keys = (
        "run.json",
        "selected.json",
        f"checkpoints/step-{step:08d}/manifest.json",
        "evaluations/adapted-test.json",
        "evaluations/adapted-test.npz",
    )
    return {
        key: json_io.digest_file(files.contained_file(output, key))
        for key in keys
    }


def run(
    *,
    model: Path | None,
    data: Path | None,
    output: Path,
    steps: int,
    context: int,
    rows: int,
    epochs: int,
    learning_rate: float = 1e-5,
    seed: int = 43,
    max_steps: int | None = None,
    test: bool = False,
    select_human: bool = False,
    platform: str = "tpu",
    trace_phases: bool = False,
    smoke: bool = False,
    block_mib: int | None = None,
    checkpoint_every: int | None = None,
) -> Path | None:
    """Train the full encoder, projector and tied text model on one device."""
    training_run.require_devices(1, platform)
    if (
        min(rows, steps, epochs) < 1
        or context < 0
        or seed < 0
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Invalid full training schedule")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    if checkpoint_every is not None and checkpoint_every < 1:
        raise ValueError("Checkpoint interval must be positive")
    blocks = None
    if smoke:
        if block_mib is not None:
            raise ValueError("Block mode requires a full mel cache")
        load = functools.partial(train_model.tiny, mode="full")
        records = train_data.tiny(rows, mode="full")
        digest = "synthetic-full-v1"
    else:
        if model is None or data is None:
            raise ValueError("Full training requires model and data paths")
        load = functools.partial(train_model.load, model, mode="full")
        if block_mib is None:
            records, digest = train_data.read(data, steps, context, mode="full")
        else:
            records, blocks = full_blocks.load(
                data, output, steps, context, block_mib
            )
            digest = blocks.digest
    if select_human and (
        smoke
        or not any(
            np.any(r.labels[r.context :] >= 0) for r in records["validation"]
        )
    ):
        raise ValueError("Human selection requires validation annotations")

    step = full_state.latest(output / "checkpoints")
    if step and not smoke and model is not None:
        cfg, layout, shapes = train_model.full_template(model)
        template = jax.eval_shape(adafactor.initialize, shapes)
        initial = None
    else:
        cfg, layout, initial = load()
        template = jax.eval_shape(adafactor.initialize, initial)
    batches = train_data.batches(
        rows, steps + context, 8 if smoke else 768, mode="full"
    )
    balance = (
        blocks.balance
        if blocks is not None
        else train_data.balancing(records["train"])
    )
    metric = "human_student/macro_f1" if select_human else "agreement/macro_f1"
    identity = _bind(
        output,
        {
            "format": "minifield.turn-full/1",
            "optimizer": adafactor.VERSION,
            "settings": dict(
                steps=steps,
                context=context,
                rows=rows,
                epochs=epochs,
                learning_rate=learning_rate,
                seed=seed,
                metric=metric,
            ),
            "source": "synthetic"
            if smoke
            else dataclasses.asdict(pretrained.BASE),
            "template": dataclasses.asdict(layout),
            "states": train_model.STATES,
            "class_weights": balance,
            "data_sha256": digest,
            **({"blocks_sha256": blocks.index_sha256} if blocks else {}),
        },
    )
    predict = functools.partial(
        train_model.full_forward, cfg, layout, scan=True
    )

    evaluator = evaluate.Evaluator(
        jax.jit(predict), {}, batches, output / "evaluations", synthetic=smoke
    )
    plan = _Plan(
        output,
        identity,
        records,
        evaluator,
        full_gradient.build(cfg, layout, balance, trace=trace_phases),
        epochs,
        learning_rate,
        seed,
        metric,
        trace_phases,
        blocks,
        checkpoint_every,
    )
    if step:
        state = full_state.restore(plan.root, template, step, plan.identity)
    else:
        assert initial is not None
        state = adafactor.initialize(initial)
    del initial
    best = _fit(plan, state, step, max_steps)
    del state
    if best is None:
        return None
    validate = not (evaluator.directory / "base-validation.json").exists()
    if validate or test or smoke:
        _, _, original = load()
        if validate:
            plan.score(original, "base-validation", "validation")
        if test or smoke:
            plan.score(original, "base-test", "test")
        del original
    selected = full_state.restore(plan.root, template, best, identity).params
    if test or smoke:
        plan.score(selected, "adapted-test", "test")
    del selected
    path = plan.root / f"step-{best:08d}"
    files.write_json(
        output / "selected.json",
        {
            "checkpoint": str(path.relative_to(output)),
            "selected_step": best,
            "identity": identity,
        },
    )
    if blocks is not None and test:
        files.write_json(
            evaluator.directory / "native-test-receipt.json",
            native_receipt(output, best),
        )
    plan.report(checkpoint=str(path), selected_step=best)
    return path
