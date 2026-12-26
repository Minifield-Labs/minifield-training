"""Replay selected turn checkpoints and measure transcript routing."""

import argparse
import functools
from pathlib import Path
from typing import Any

import jax

from examples.turn_detection import compressed
from examples.turn_detection import decisions
from examples.turn_detection import evaluate
from examples.turn_detection import independent
from examples.turn_detection import precision
from examples.turn_detection import replay
from examples.turn_detection import series
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.engine import training_run
from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import text

TRAINED = {"B": "lora", "C": "lora", "D": "upper", "E": "full"}
VARIANTS = ("A", *TRAINED, *precision.VARIANTS)
_CACHE = {"lora": "features", "upper": "upper", "full": "full"}
type Loaded = tuple[text.Config, train_model.Template, types.Parameters]
type Report = dict[str, Any]


def inputs(root: Path, variant: str) -> tuple[Path, Path, Path]:
    """Resolve the run, descriptor and native test trace for a variant."""
    runs = series.paths(root)
    if variant in precision.VARIANTS:
        run = root / "checkpoints/precision" / variant
        return run, run / "model/manifest.json", run / "evaluations/test.npz"
    if variant not in VARIANTS:
        raise ValueError("Unknown comparison variant")
    run = runs["B" if variant == "A" else variant]
    descriptor = {"A": "run.json", "E": "selected.json"}.get(
        variant, "adapter/config.json"
    )
    stem = "base" if variant == "A" else "adapted"
    return run, run / descriptor, run / "evaluations" / f"{stem}-test.npz"


def native(
    root: Path,
    run: Path,
    mode: str,
    model: Path,
    path: Path,
    *,
    cache: Path | None = None,
) -> Loaded:
    """Recover test predictions using the training forward and cache."""
    recipe = files.read_json(run, "run.json")
    settings = recipe["settings"]
    steps, context = settings["steps"], settings["context"]
    data, digest = train_data.read(
        cache if cache is not None else root / "datasets" / _CACHE[mode],
        steps,
        context,
        mode=mode,
    )
    if recipe["data_sha256"] != digest:
        raise ValueError("Test data differs from training cache")
    records = data["test"]
    del data
    if mode == "full":
        cfg, layout, params = compressed.load_winner(mode, run, model)
        predict = functools.partial(
            train_model.full_forward, cfg, layout, scan=True
        )
        base: types.Parameters = {}
    else:
        cfg, layout, base = train_model.load(model, mode="full")
        params, alpha = compressed.load_adapter(mode, run)
        predict = functools.partial(
            train_model.forward, cfg, layout, alpha=alpha, upper=mode == "upper"
        )
    evaluator = evaluate.Evaluator(
        jax.jit(predict),
        base,
        train_data.batches(settings["rows"], steps + context, 768, mode=mode),
        path.parent,
    )
    evaluator.score(records, params, path.stem)
    if mode == "full":
        return cfg, layout, params
    for key in tuple(params):
        if key.startswith(audio.UPPER_PREFIXES):
            base[key] = params.pop(key).astype(base[key].dtype)
    placement = compressed.placement_for(settings)
    return cfg, layout, compressed.merge(base, params, alpha, placement)


def source_identity(root: Path, variant: str, descriptor: Path) -> Report:
    """Bind a comparison to its selected checkpoint descriptor."""
    return {
        "variant": variant,
        "descriptor": descriptor.relative_to(root).as_posix(),
        "sha256": json_io.digest_file(descriptor),
        "model": "models/d1-omni",
    }


def load(variant: str, run: Path, model: Path) -> Loaded:
    """Load the same merged or reconstructed weights for both cohorts."""
    if variant in precision.VARIANTS:
        return precision.load_export(run.parent, model, variant)
    if variant == "A":
        return train_model.load(model, mode="full")
    return compressed.load_winner(TRAINED[variant], run, model)


def verify(root: Path, result: Report, source: Report) -> None:
    """Check saved source identity and every referenced trace."""
    if source != result["source"]:
        raise ValueError("Comparison source changed")
    if result.get("independent_decoded") is not None:
        manifest = root / "datasets/independent/teacher-labels/manifest.json"
        if (
            result["decoded_manifest_sha256"] != json_io.digest_file(manifest)
            or result["decoded_trace_sha256"] != result["sha256"]["external"]
        ):
            raise ValueError("Decoded evaluation inputs changed")
    for key, path in result["paths"].items():
        if (
            json_io.digest_file(files.contained_file(root, path))
            != result["sha256"][key]
        ):
            raise ValueError(f"Comparison trace changed: {path}")


def compare(
    root: Path,
    variant: str,
    *,
    external: bool = False,
    platform: str | None = None,
) -> Report:
    """Reuse finished comparisons and optionally add external mel replay."""
    model = root / "models/d1-omni"
    run, descriptor, test = inputs(root, variant)
    directory = root / "evaluations/comparison" / variant
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "metrics.json"
    identity = source_identity(root, variant, descriptor)
    weights: Loaded | None = None
    result: Report | None = None
    if output.exists():
        result = files.read_json(directory, "metrics.json")
        verify(root, result, identity)
    if platform is not None and (
        result is None or (external and result["independent"] is None)
    ):
        training_run.require_devices(1, platform)
    if result is None:
        if variant in ("C", "D", "E") and not test.exists():
            weights = native(root, run, TRAINED[variant], model, test)
        replayed = replay.trace(test)
        if weights is None:
            weights = load(variant, run, model)
        result = {
            "variant": variant,
            "source": identity,
            "paths": {"test": test.relative_to(root).as_posix()},
            "sha256": {"test": json_io.digest_file(test)},
            "replay": replayed,
            "decisions": decisions.measure(model, weights[0], weights[2]),
            "independent": None,
            "independent_decoded": None,
        }
        files.write_json(output, result)
    trace = None
    if external and result["independent"] is None:
        records, digest = train_data.read(
            root / "datasets/independent/full",
            32,
            8,
            mode="full",
            evaluation_only=True,
        )
        if weights is None:
            weights = load(variant, run, model)
        precision.score(*weights, records["test"], directory, "external")
        path = directory / "external.npz"
        del records
        trace = independent.load(path)
        result["independent"] = independent.measure(trace)
        result["paths"]["external"] = path.relative_to(root).as_posix()
        result["sha256"]["external"] = json_io.digest_file(path)
        result["external_cache_sha256"] = digest
        files.write_json(output, result)
    if external and result.get("independent_decoded") is None:
        targets = root / "datasets/independent/teacher-labels"
        path = files.contained_file(root, result["paths"]["external"])
        result["independent_decoded"] = independent.measure(
            trace if trace is not None else path, decoded=targets
        )
        result["decoded_manifest_sha256"] = json_io.digest_file(
            targets / "manifest.json"
        )
        result["decoded_trace_sha256"] = result["sha256"]["external"]
        files.write_json(output, result)
    return result


def main() -> None:
    """Run one selected model per process to bound accelerator memory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--platform", choices=("tpu", "gpu"), default="tpu")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    result = compare(
        args.root, args.variant, external=args.external, platform=args.platform
    )
    print(
        args.variant,
        result["replay"]["agreement"]["macro_f1"],
        result["decisions"]["correct"],
        flush=True,
    )


if __name__ == "__main__":
    main()
