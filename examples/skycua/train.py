"""Train and evaluate the four-stage SkyCUA curriculum on one TPU."""

import argparse
from collections.abc import Generator
import contextlib
import dataclasses
from pathlib import Path
import random
import subprocess
import time

import jax
import numpy as np
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from examples.skycua import corpus
from examples.skycua import learn
from examples.skycua import loader
from examples.skycua import metrics
from examples.skycua import persist
from examples.skycua import policy
from examples.skycua import records
from examples.skycua import schedule
from examples.skycua import stage
from minifield_training.core import json_io
from minifield_training.kernels import types
from minifield_training.models.d1_omni import pretrained
from minifield_training.models.d1_omni import text
from minifield_training.models.d1_omni import vision


def _revision() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()


def _event(name: str, **fields: object) -> None:
    print(
        name, json_io.canonical({"utc": int(time.time()), **fields}), flush=True
    )


def _progress(
    window: list[types.DeviceBatch],
    step: int,
    stage_name: str,
    start: float,
    count: int,
) -> None:
    rows = jax.device_get(window)
    values = {
        key: round(
            float(np.mean([row[key] for row in rows])),
            11 if key.endswith("_lr") else 5,
        )
        for key in rows[0]
    }
    rate = count / max(1e-6, time.monotonic() - start)
    _event(
        "TRAIN", step=step, stage=stage_name, rows_s=round(rate, 2), **values
    )


class Run:
    """Share the data split, stream, save protocol and training loop."""

    def __init__(self, args: argparse.Namespace, recipe: learn.Recipe) -> None:
        self.args = args
        self.commit = _revision()
        self.recipe = recipe
        self.root = Path(args.root)
        self.out = Path(args.output)
        self.out.mkdir(parents=True, exist_ok=True)
        dataset = corpus.read(self.root / "data")
        self.validation = dataset.validation
        self.steps = schedule.build(
            dataset.train, recipe.batch_size, recipe.seed
        )
        tower = vision.Config()
        image_base, self.base = policy.load(self.root / "model", tower)
        self.encoder = learn.Encoder(tower, image_base)
        self.tokenizer = Tokenizer.from_file(
            str(self.root / "model" / "tokenizer.json")
        )
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        frame = policy.layout(self.tokenizer)
        self.model = learn.Learner(
            text.Config(), frame, recipe, len(self.steps)
        )
        self.identity: dict[str, object] = {
            "version": 1,
            "recipe": dataclasses.asdict(recipe),
            "layout": dataclasses.asdict(frame),
            "data": stage.DATA_REVISION,
            "base": pretrained.BASE.revision,
            "replay": schedule.REPLAY_PERCENT,
            "stages": records.STAGES,
            "steps": len(self.steps),
            "admitted": {k: len(v) for k, v in dataset.train.items()},
            "jax": jax.__version__,
        }
        _event(
            "READY",
            commit=self.commit,
            examples=sum(s.valid for s in self.steps),
            **self.identity,
        )

    def stream(
        self, steps: list[schedule.Step], *, recipe: learn.Recipe | None = None
    ) -> Generator[types.HostBatch, None, None]:
        """Prefetch training inputs or score a fixed stream at another size."""
        cfg = recipe or self.recipe
        return loader.stream(
            steps,
            self.root / "data",
            self.tokenizer,
            cfg.length,
            cfg.height,
            cfg.width,
            self.args.workers,
        )

    def evaluate(
        self,
        params: types.Parameters,
        step: int,
        names: tuple[str, ...],
        limit: int = 0,
    ) -> None:
        """Use deterministic validation probes and complete final splits."""
        reports = {}
        for name in names:
            rows = self.validation[name]
            if limit and limit < len(rows):
                rows = random.Random(self.recipe.seed).sample(rows, limit)
            batches = schedule.batches(name, rows, self.recipe.batch_size)
            report = metrics.Report()
            with contextlib.closing(self.stream(batches)) as stream:
                for host in stream:
                    result = self.model.predict(
                        params, self.base, self.encoder(host)
                    )
                    report.update(jax.device_get(result), host)
            scores = report.result()
            _event("EVAL", step=step, stage=name, rows=len(rows), **scores)
            reports[name] = scores
        target = self.out / f"eval-{step:08d}-{limit}.json"
        target.write_text(
            json_io.canonical(
                {
                    "step": step,
                    "commit": self.commit,
                    "limit": limit,
                    "metrics": reports,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        if self.args.gcs:
            persist.upload_report(target, self.args.gcs)

    def initialize(self) -> learn.State:
        """Return the initial policy and its optimizer state."""
        return self.model.initialize()

    def advance(
        self, state: learn.State, host: types.HostBatch, index: int
    ) -> tuple[learn.State, types.DeviceBatch]:
        """Update once. Index counts previously committed steps."""
        del index
        return self.model.train(state, self.base, self.encoder(host))

    def interval(self, cursor: int, last_save: float) -> tuple[bool, bool]:
        """Return save and validation flags at this update."""
        end = cursor == len(self.steps)
        boundary = (
            end or self.steps[cursor - 1].stage != self.steps[cursor].stage
        )
        save = (
            boundary
            or cursor == 10
            or cursor % 1000 == 0
            or time.monotonic() - last_save >= 1800
        )
        return save, cursor == 500 or (boundary and not end)

    def train(self) -> None:
        """Restore a verified cursor or start a new single pass."""
        state = self.initialize()
        start = 0
        if self.args.resume:
            start, state = persist.restore(
                self.args.resume, state, self.identity
            )
        if not 0 <= start <= len(self.steps):
            raise ValueError("Invalid optimizer cursor")
        _event(
            "START",
            step=start,
            parameters=sum(x.size for x in state["params"].values()),
        )
        if self.args.evaluate_only:
            if not start:
                raise ValueError("Provide a trained snapshot for evaluation")
        elif start < len(self.steps):
            state, start = self._updates(state, start)
        complete = start == len(self.steps) or self.args.evaluate_only
        if complete and not self._expired():
            self.evaluate(state["params"], start, records.STAGES)
            _event("EVALUATED", step=start)
            return
        _event("PAUSED", step=start, total=len(self.steps))

    def _expired(self) -> bool:
        return bool(self.args.stop_at and time.time() >= self.args.stop_at)

    def _updates(
        self, state: learn.State, start: int
    ) -> tuple[learn.State, int]:
        window: list[types.DeviceBatch] = []
        count = 0
        mark = last_save = time.monotonic()
        cursor = start
        with contextlib.closing(self.stream(self.steps[start:])) as stream:
            for cursor, host in enumerate(stream, start + 1):
                current = self.steps[cursor - 1]
                state, terms = self.advance(state, host, cursor - 1)
                window.append(terms)
                count += current.valid
                stop = self._expired() or cursor == self.args.until_step
                save, probe = self.interval(cursor, last_save)
                save = save or stop
                if save or probe or cursor % 50 == 0 or cursor == start + 1:
                    _progress(window, cursor, current.stage, mark, count)
                    count = 0
                    window.clear()
                    if save:
                        path = persist.save(
                            self.out,
                            cursor,
                            state,
                            self.identity,
                            self.args.gcs,
                        )
                        last_save = time.monotonic()
                        _event(
                            "SAVED",
                            step=cursor,
                            name_on_disk=path.name,
                            mirrored=bool(self.args.gcs),
                        )
                    if stop:
                        break
                    if probe:
                        names = tuple(
                            dict.fromkeys(("grounding", current.stage))
                        )
                        self.evaluate(state["params"], cursor, names, 256)
                    mark = time.monotonic()
        return state, cursor


def arguments(description: str | None) -> argparse.ArgumentParser:
    """Common training, recovery and evaluation options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--gcs")
    parser.add_argument("--stop-at", type=int, default=0)
    parser.add_argument("--until-step", type=int, default=0)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    return parser


def main() -> None:
    """Run one training recipe on the provisioned chip."""
    parser = arguments(__doc__)
    defaults = learn.Recipe()
    for key, value in dataclasses.asdict(defaults).items():
        parser.add_argument(
            "--" + key.replace("_", "-"), type=type(value), default=value
        )
    args = parser.parse_args()
    recipe = learn.Recipe(
        **{k: getattr(args, k) for k in dataclasses.asdict(defaults)}
    )
    if jax.default_backend() != "tpu" or jax.device_count() != 1:
        raise RuntimeError("Expected one TPU")
    _event("DEVICE", device=str(jax.devices()[0]), commit=_revision())
    Run(args, recipe).train()


if __name__ == "__main__":
    main()
