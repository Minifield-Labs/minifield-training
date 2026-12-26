"""Select a turn model on validation and replay its packed variants."""

import argparse
from collections.abc import Sequence
import dataclasses
import functools
import json
from pathlib import Path
import sys

import jax
import numpy as np

from examples.turn_detection import compressed
from examples.turn_detection import evaluate
from examples.turn_detection import merge_check
from examples.turn_detection import qat
from examples.turn_detection import series
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.engine import training_run
from minifield_training.kernels import types
from minifield_training.models.d1_omni import text

VARIANTS = ("bf16", "fp8", "int8", "int4", "qat-int4")


@dataclasses.dataclass(frozen=True)
class Candidate:
    """One validation-selected checkpoint and its independent replay score."""

    mode: str
    run: Path
    step: int
    macro_f1: float
    checkpoint_sha256: str

    def identity(self) -> dict[str, object]:
        """Keep run identity independent of the current Drive mount."""
        return {
            "mode": self.mode,
            "step": self.step,
            "agreement/macro_f1": self.macro_f1,
            "checkpoint_sha256": self.checkpoint_sha256,
        }


def _candidate(
    mode: str, run: Path, records: Sequence[train_data.Window]
) -> Candidate:
    if mode not in ("lora", "upper", "full"):
        raise ValueError(f"Invalid candidate mode: {mode}")
    if mode == "full":
        config = json.loads(
            files.contained_file(run, "selected.json").read_text(
                encoding="utf-8"
            )
        )
        step = config["selected_step"]
        descriptor = files.contained_file(
            run, f"checkpoints/step-{step:08d}/manifest.json"
        )
    else:
        descriptor = files.contained_file(run, "adapter/config.json")
        config = json.loads(descriptor.read_text(encoding="utf-8"))
        if config["settings"].get("mode", "lora") != mode:
            raise ValueError("Candidate mode mismatch")
        step = config["step"]
    path = files.contained_file(run, f"evaluations/validation-{step:08d}.npz")
    with np.load(path, allow_pickle=False) as trace:
        scores = trace["student_logits"]
        sessions, offsets, teacher, labels, playing = evaluate.timeline(records)
        if (
            scores.shape != teacher.shape
            or not np.isfinite(scores).all()
            or not np.array_equal(trace["sessions"], sessions)
            or not np.array_equal(trace["offsets"], offsets)
            or not np.array_equal(trace["labels"], labels)
            or not np.array_equal(trace["playing"], playing)
            or not np.array_equal(trace["teacher_logits"], teacher)
        ):
            raise ValueError(
                f"Validation trace differs from feature cache: {path}"
            )
    starts = np.zeros(playing.shape, np.bool_)
    starts[offsets[:-1]] = True
    metrics = evaluate.compare(
        teacher.argmax(-1).astype(np.int32),
        scores.argmax(-1).astype(np.int32),
        playing,
        starts,
    )
    return Candidate(
        mode, run, step, metrics["macro_f1"], json_io.digest_file(descriptor)
    )


def select(
    candidates: Sequence[tuple[str, Path]],
    records: Sequence[train_data.Window],
    directory: Path,
    digest: str,
) -> Candidate:
    """Use matching validation intervals only, with ties in argument order."""
    if not candidates or len({path.resolve() for _, path in candidates}) != len(
        candidates
    ):
        raise ValueError("Expected distinct candidate runs")
    results = [_candidate(mode, run, records) for mode, run in candidates]
    winner = max(results, key=lambda item: item.macro_f1)
    selection = {
        "candidates": [c.identity() for c in results],
        "selected": winner.identity(),
        "data_sha256": digest,
    }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "selection.json"
    if path.exists():
        if path.read_text(encoding="utf-8") != json_io.canonical(selection):
            raise ValueError(
                "Precision inputs changed. Choose a fresh output directory."
            )
    else:
        files.write_json(path, selection)
    print(json_io.canonical(selection), flush=True)
    return winner


_replay = jax.jit(train_model.full_forward, static_argnums=(0, 1))


def score(
    cfg: text.Config,
    layout: train_model.Template,
    weights: types.Parameters,
    records: Sequence[train_data.Window],
    directory: Path,
    name: str,
    *,
    rows: int = 1,
) -> dict[str, float]:
    """Score speech, projector and language weights from mel windows."""
    evaluator = evaluate.Evaluator(
        functools.partial(_replay, cfg, layout),
        {},
        train_data.batches(rows, 40, 768, mode="full"),
        directory,
    )
    results = evaluator.score(records, weights, name)
    print(name, results["agreement/macro_f1"], flush=True)
    return results


def _encoding(variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown precision variant: {variant}")
    return "int4" if variant == "qat-int4" else variant


def test_complete(folder: Path, variant: str) -> bool:
    """Check for a held-out replay and, for BF16, its merge control."""
    required = ["summary.json", "model/manifest.json", "evaluations/test.npz"]
    if variant == "bf16":
        required.append("evaluations/merge.json")
    return all((folder / name).is_file() for name in required) and isinstance(
        files.read_json(folder, "summary.json").get("test"), dict
    )


def run_test(
    model: Path,
    data: Path,
    output: Path,
    candidates: Sequence[tuple[str, Path]],
    variant: str,
    *,
    platform: str,
) -> None:
    """Replay ordered candidates, probing a new QAT run in a separate child."""
    folder = output / variant
    if test_complete(folder, variant):
        return
    args: list[str | Path] = [
        "--model",
        model,
        "--data",
        data,
        "--output",
        output,
        "--platform",
        platform,
    ]
    for mode, run in candidates:
        args.extend(("--candidate", mode, run))
    args.extend(("--variant", variant))
    if (
        variant == "qat-int4"
        and not (folder / "model").exists()
        and not series.has_checkpoint(folder / "training")
    ):
        series.invoke("precision", *args, "--max-steps", "2", "--trace-phases")
    series.invoke("precision", *args, "--test")


def _metadata(root: Path, variant: str) -> dict[str, object]:
    return {
        "variant": variant,
        "selection_sha256": json_io.digest_file(
            files.contained_file(root, "selection.json")
        ),
        "format": "minifield.turn-precision/1",
    }


def load_export(
    root: Path, model: Path, variant: str
) -> tuple[text.Config, train_model.Template, types.Parameters]:
    """Read a checked packed model for turn or decision evaluation."""
    precision = _encoding(variant)
    directory = root / variant / "model"
    manifest = json.loads(
        files.contained_file(directory, "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    if manifest["metadata"] != _metadata(root, variant):
        raise ValueError("Wrong precision variant or selection")
    cfg, layout, template = train_model.full_template(model)
    return cfg, layout, compressed.load(directory, template, precision)


def _publish(
    model: Path,
    root: Path,
    variant: str,
    winner: Candidate,
    records: dict[str, list[train_data.Window]],
    digest: str,
    *,
    platform: str,
    max_steps: int | None,
    trace_phases: bool,
) -> bool:
    directory = root / variant / "model"
    if directory.exists():
        return True
    precision = _encoding(variant)
    metadata = _metadata(root, variant)
    cfg, layout, weights = compressed.load_winner(
        winner.mode, winner.run, model
    )
    if variant == "qat-int4":
        prepared = compressed.apply(weights, "int4", skip_lora=True)
        del weights
        factors = qat.fit(
            cfg,
            layout,
            prepared,
            records,
            directory.parent / "training",
            metadata,
            digest,
            platform=platform,
            max_steps=max_steps,
            trace_phases=trace_phases,
        )
        del prepared
        if factors is None:
            return False
        _, _, base = compressed.load_winner(winner.mode, winner.run, model)
        weights = compressed.merge(base, factors, 64.0)
        del base
    directory.parent.mkdir(parents=True, exist_ok=True)
    compressed.save(directory, weights, precision, metadata)
    return True


def main() -> None:
    """Run each variant separately to release compiler and device memory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--candidate",
        nargs=2,
        action="append",
        required=True,
        metavar=("MODE", "RUN"),
    )
    parser.add_argument("--variant", choices=(*VARIANTS, "all"), default="all")
    parser.add_argument(
        "--platform", choices=("cpu", "tpu", "gpu"), default="tpu"
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--trace-phases", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--extra", type=Path)
    args = parser.parse_args()
    if args.variant == "all":
        for variant in VARIANTS:
            series.invoke("precision", *sys.argv[1:], "--variant", variant)
        return
    training_run.require_devices(1, args.platform)
    splits: tuple[str, ...] = ("validation",)
    if args.test:
        splits += ("test",)
    if (
        args.variant == "qat-int4"
        and not (args.output / args.variant / "model").exists()
    ):
        splits = ("train", *splits)
    records, digest = train_data.read(
        args.data, 32, 8, mode="full", splits=splits
    )
    candidates = [(mode, Path(path)) for mode, path in args.candidate]
    winner = select(candidates, records["validation"], args.output, digest)
    if not _publish(
        args.model,
        args.output,
        args.variant,
        winner,
        records,
        digest,
        platform=args.platform,
        max_steps=args.max_steps,
        trace_phases=args.trace_phases,
    ):
        return
    records.pop("train", None)
    directory = args.output / args.variant / "evaluations"
    cfg, layout, weights = load_export(args.output, args.model, args.variant)
    validation_records = records["validation"]
    validation = score(
        cfg, layout, weights, validation_records, directory, "validation"
    )
    artifact = directory.parent / "model"
    size = sum(
        item.stat().st_size for item in artifact.rglob("*") if item.is_file()
    )
    manifest = json.loads(
        (artifact / "manifest.json").read_text(encoding="utf-8")
    )
    summary = {
        "variant": args.variant,
        "coverage": manifest["coverage"],
        "model_bytes": size,
        "reconstructed_bytes": sum(leaf.nbytes for leaf in weights.values()),
        "compute_weights": "bfloat16",
        "agreement/macro_f1": validation["agreement/macro_f1"],
        "agreement/accuracy": validation["agreement/accuracy"],
        "manifest_sha256": json_io.digest_file(artifact / "manifest.json"),
    }
    if args.test:
        summary["test"] = score(
            cfg, layout, weights, records["test"], directory, "test"
        )
    if args.extra:
        del records
        extra, _ = train_data.read(
            args.extra, 32, 8, mode="full", evaluation_only=True
        )
        summary["extra"] = score(
            cfg, layout, weights, extra["test"], directory, "extra"
        )
    files.write_json(directory.parent / "summary.json", summary)
    print(json_io.canonical(summary), flush=True)
    if args.variant == "bf16":
        del weights
        merge_check.check(
            args.model,
            winner.mode,
            winner.run,
            winner.step,
            validation_records,
            directory,
        )


if __name__ == "__main__":
    main()
