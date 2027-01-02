"""Continue the same SkyCUA checkpoint with low-rank or full-weight updates."""

import argparse
import dataclasses
from pathlib import Path
import random

import jax
import jax.numpy as jnp

from examples.skycua import choices
from examples.skycua import full
from examples.skycua import learn
from examples.skycua import persist
from examples.skycua import policy
from examples.skycua import retention
from examples.skycua import schedule
from examples.skycua import train
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types
from minifield_training.optimizers import schedule as rates


def shuffle(
    steps: list[schedule.Step], size: int, seed: int
) -> list[schedule.Step]:
    """Reshuffle the first pass with its replay rows. Drop padding."""
    rows = [r for s in steps for r in s.rows[: s.valid]]
    random.Random(seed).shuffle(rows)
    return schedule.batches("mixed", rows, size)


class Continuation(train.Run):
    """Compare two strategies on the same parent and observations."""

    def __init__(self, args: argparse.Namespace) -> None:
        parent, self.policy = persist.adapter(args.parent)
        recipe = learn.Recipe(**parent["recipe"])
        super().__init__(args, recipe)
        if (
            json_io.digest(self.identity) != json_io.digest(parent)
            or args.parent.name != f"step-{len(self.steps):08d}"
        ):
            raise ValueError("Expected the completed original curriculum")
        if args.score_size and not (args.evaluate_only and args.resume):
            raise ValueError(
                "A scoring override requires a restored evaluation"
            )
        if args.match_prompt:
            self.policy.update(
                policy.init_match(self.model.cfg, jax.random.key(args.seed))
            )
            self.identity["matcher"] = "four-head-v1"
        self.original = recipe
        self.recipe = dataclasses.replace(recipe, rate=args.rate).resized(
            args.size
        )
        self.steps = shuffle(self.steps, recipe.batch_size, args.seed)
        count = len(self.steps)
        self.model = learn.Learner(
            self.model.cfg,
            self.model.layout,
            self.recipe,
            count,
            separate_heads=True,
            match_prompt=args.match_prompt,
        )
        self.review = retention.Review(
            self, self.model, recipe=self.recipe.resized(args.score_size)
        )
        self.dense = (
            full.Full(self.model, self.encoder) if args.mode == "full" else None
        )
        if not 0 < args.backbone_rate < 1 or not 0 <= args.until_step <= count:
            raise ValueError("Invalid SFT rate or stop step")
        curve = rates.WarmupCosine(round(count * 0.03), count)
        self.scale = jax.jit(curve.factor)
        self.identity.update(
            recipe=dataclasses.asdict(self.recipe),
            steps=count,
            continuation={
                "mode": args.mode,
                "order_seed": args.seed,
                "backbone_rate": args.backbone_rate if self.dense else None,
                "schedule": dataclasses.asdict(curve) if self.dense else None,
                "parent": json_io.digest_file(args.parent / "manifest.json"),
            },
        )
        size = sum(
            x.size
            for k, x in self.policy.items()
            if not (self.dense and policy.is_adapter(k))
        )
        if self.dense:
            size += sum(
                x.size for x in (self.encoder.weights | self.base).values()
            )
        print(
            "CONTINUATION",
            json_io.canonical(self.identity),
            "trainable",
            size,
            flush=True,
        )

    def initialize(self) -> learn.State:
        """Score the parent first and create fresh optimizer slots."""
        self.evaluate(self.policy, 0, ())
        heads = self.policy
        self.policy = {}
        if not self.dense:
            return {"params": heads, "opt": self.model.tx.init(heads)}
        if self.encoder.weights.keys() & self.base.keys():
            raise ValueError("Overlapping language and image weights")
        state = self.dense.initialize(self.encoder.weights | self.base, heads)
        self.encoder.weights.clear()
        self.base.clear()
        return state

    def advance(
        self, state: learn.State, host: types.HostBatch, index: int
    ) -> tuple[learn.State, types.DeviceBatch]:
        """Give both arms the same AdamW schedule on the decision heads."""
        if not self.dense:
            return super().advance(state, host, index)
        rate = (
            self.scale(jnp.asarray(index, jnp.int32)) * self.args.backbone_rate
        )
        result, terms = self.dense.advance(state, host, index, rate)
        return result, dict(terms, backbone_lr=rate)

    def interval(self, cursor: int, last_save: float) -> tuple[bool, bool]:
        """Checkpoint and measure the same early and quarter-pass milestones."""
        del last_save
        probe = cursor in (
            500,
            *(round(len(self.steps) * n / 4) for n in range(1, 4)),
        )
        return probe or cursor == len(self.steps), probe

    def evaluate(
        self,
        params: types.Parameters,
        step: int,
        names: tuple[str, ...],
        limit: int = 0,
    ) -> None:
        """Always score all validation rows and compare with the same parent."""
        del names, limit
        masters, heads = policy.split(params)
        if self.dense and step:
            pixels, language = full.compute(masters)
            encoder = learn.Encoder(self.encoder.tower, pixels)
        else:
            language, encoder = self.base, self.encoder
        identity = self.identity
        if self.args.score_size:
            identity = dict(identity, score_size=self.args.score_size)
        if self.args.ablate:
            identity = dict(identity, ablate=self.args.ablate)
            heads = policy.ablate(heads, self.args.ablate)
        if not step:
            baseline = files.read_json(
                self.args.audit.parent, self.args.audit.name
            )
            results = self.review.baseline(self.original, heads, baseline)
        else:
            results = self.review.evaluate(step, encoder, language, heads)
        self._record("retention", step, identity=identity, scores=results)
        if self.args.evaluate_only and step:
            captures = self.review.captures
            checks = choices.compare(captures[0], captures[step])
            link = {
                "snapshot": json_io.digest_file(
                    self.args.resume / "manifest.json"
                ),
                "evaluation": json_io.digest(results),
            }
            extra = {}
            reference = self.args.operation_reference
            if reference:
                extra["reference_manifest"] = json_io.digest_file(
                    reference / "manifest.json"
                )
                matrix = persist.operation_head(reference, self.identity)
                checks["updated_with_reference_head"] = captures[step].score(
                    matrix
                )
            ranks = {
                name: entry.pop("retrieval") for name, entry in checks.items()
            }
            self._record(
                "choices",
                step,
                **link,
                comparisons=checks | extra,
                targets={
                    "parent": captures[0].targets,
                    "updated": captures[step].targets,
                },
            )
            self._record("keyboard", step, **link, comparisons=ranks | extra)
            self._record(
                "clicks",
                step,
                **link,
                parent=captures[0].ranked_clicks(),
                updated=captures[step].ranked_clicks(),
            )
        stats = jax.devices()[0].memory_stats() or {}
        print(
            "REVIEWED",
            step,
            json_io.digest(results),
            "peak_bytes",
            stats.get("peak_bytes_in_use"),
            flush=True,
        )

    def _record(self, name: str, step: int, **fields: object) -> None:
        """Keep the first revision and require exact replay of its results."""
        path = self.out / f"{name}-{step:08d}.json"
        report = {"step": step, **fields}
        if path.exists():
            previous = files.read_json(self.out, path.name)
            previous.pop("commit")
            if json_io.digest(previous) != json_io.digest(report):
                raise ValueError(f"Restored {name} scores or identity differ")
        else:
            files.write_json(path, {"commit": self.commit, **report})
        if self.args.gcs:
            persist.upload_report(path, self.args.gcs)


def main() -> None:
    """Run one arm of the matched additional pass."""
    parser = train.arguments(__doc__)
    parser.add_argument("--mode", choices=("lora", "full"), required=True)
    parser.add_argument("--match-prompt", action="store_true")
    parser.add_argument("--ablate", choices=("off", "uniform"))
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--operation-reference", type=Path)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--rate", type=float, default=1e-5)
    parser.add_argument("--backbone-rate", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=402)
    for flag in ("--size", "--score-size"):
        parser.add_argument(
            flag, type=int, nargs=2, metavar=("WIDTH", "HEIGHT")
        )
    args = parser.parse_args()
    if args.match_prompt and args.mode != "lora":
        parser.error("Use --match-prompt with --mode lora")
    if args.ablate and not (
        args.match_prompt and args.evaluate_only and args.resume
    ):
        parser.error("A matcher control requires a restored matcher evaluation")
    if args.operation_reference and not args.evaluate_only:
        parser.error("Use --operation-reference only with --evaluate-only")
    if jax.default_backend() != "tpu" or jax.device_count() != 1:
        raise RuntimeError("Expected one TPU")
    Continuation(args).train()


if __name__ == "__main__":
    main()
