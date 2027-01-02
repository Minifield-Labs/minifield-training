"""Score one direct UI decision per ScreenSpot-v2 instruction."""

import argparse
import dataclasses
from pathlib import Path
import zipfile

import numpy as np

from examples.skycua import compare
from examples.skycua import learn
from examples.skycua import persist
from examples.skycua import policy
from examples.skycua import predict
from examples.skycua import screenspot
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types


def _inputs(
    archive: zipfile.ZipFile,
    rows: list[screenspot.Item],
    engine: predict.Predictor,
    recipe: learn.Recipe,
) -> types.HostBatch:
    observations = [
        predict.observation(
            screenspot.load_image(archive, item.filename),
            item.record.prompt,
            engine.tokenizer,
            recipe,
        )
        for item in rows
    ]
    return {
        k: np.concatenate([v[k] for v in observations]) for k in observations[0]
    }


def main() -> None:
    """Evaluate the same policy at its training size or a supplied size."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT")
    )
    parser.add_argument("--ablate", choices=("off", "uniform"))
    parser.add_argument("--versus", type=Path)
    parser.add_argument("--gcs")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    root = args.root
    overlap = files.read_json(root, "overlap.json")
    engine = predict.load(root / "model", args.snapshot)
    if args.ablate:
        engine = dataclasses.replace(
            engine, params=policy.ablate(engine.params, args.ablate)
        )
    recipe = engine.learner.recipe.resized(args.size)

    def infer(
        archive: zipfile.ZipFile, rows: list[screenspot.Item]
    ) -> types.HostBatch:
        return engine(_inputs(archive, rows, engine, recipe))

    report = screenspot.evaluate(
        infer, recipe.batch_size, root / "screenspot", overlap
    )
    report.update(
        revision=screenspot.REVISION,
        snapshot=json_io.digest_file(args.snapshot / "manifest.json"),
        overlap=json_io.digest(overlap),
        size=list(recipe.size),
        train_size=list(engine.learner.recipe.size),
    )
    if args.ablate:
        report["ablate"] = args.ablate
    if args.versus:
        original = files.read_json(args.versus.parent, args.versus.name)
        if report["overlap"] != original["overlap"]:
            raise ValueError("Different overlap reports")
        report["paired"] = compare.paired(
            report["screens"], original["screens"]
        )
    files.write_json(args.output, report)
    if args.gcs:
        persist.upload_report(args.output, args.gcs)
    print("SCREENS", json_io.canonical(report["scores"]), flush=True)


if __name__ == "__main__":
    main()
