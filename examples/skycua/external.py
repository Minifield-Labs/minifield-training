"""Score one direct UI decision per ScreenSpot-v2 instruction."""

import argparse
import collections
from collections.abc import Callable
import math
from pathlib import Path
from typing import Any
import zipfile

import numpy as np

from examples.skycua import compare
from examples.skycua import learn
from examples.skycua import metrics
from examples.skycua import persist
from examples.skycua import predict
from examples.skycua import records
from examples.skycua import schedule
from examples.skycua import screenspot
from examples.skycua import stage
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types


def outcome(item: screenspot.Item, action: int, x: float, y: float) -> str:
    """Use the same normalized distance bands at every input size."""
    box = item.record.box
    if box is None or not np.isfinite([x, y]).all():
        raise ValueError("Missing box or nonfinite point")
    if action != records.ACTIONS.index("click"):
        return "other"
    dx = max(box[0] - x, 0, x - box[2])
    dy = max(box[1] - y, 0, y - box[3])
    gap = math.hypot(dx, dy)
    if gap == 0:
        return "hit"
    if gap <= metrics.POINT_TOLERANCE:
        return "edge"
    return "near" if gap <= 0.1 else "far"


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


def groups(item: screenspot.Item, frame: dict[str, Any]) -> list[str]:
    """Retain the published set and report sensitivity to similar frames."""
    names = ["all", item.platform, item.kind, item.platform + "/" + item.kind]
    if item.clipped:
        names.append("clipped")
    if not frame["same_bytes"] and not frame["same_pixels"]:
        names.append("no_exact")
        if frame["thumbnail_rmse"] > 5:
            names.append("distinct")
    return names


def evaluate(
    infer: Callable[[zipfile.ZipFile, list[screenspot.Item]], types.HostBatch],
    recipe: learn.Recipe,
    root: Path,
    overlap: dict[str, Any],
) -> dict[str, Any]:
    """Return aggregate and per-screen counts in benchmark order."""
    if (
        overlap["data"] != stage.DATA_REVISION
        or overlap["revision"] != screenspot.REVISION
    ):
        raise ValueError("Mismatched overlap report")
    counts = collections.Counter[str]()
    successes = collections.Counter[str]()
    outcomes = {kind: collections.Counter[str]() for kind in ("text", "icon")}
    clusters = metrics.Screens()
    with screenspot.open_archive(root) as archive:
        tasks = screenspot.questions(root, archive)
        by_record = {id(t.record): t for t in tasks}
        for step in schedule.batches(
            "grounding", [t.record for t in tasks], recipe.batch_size
        ):
            rows = [by_record[id(r)] for r in step.rows]
            pred = infer(archive, rows)
            hits = []
            for i, item in enumerate(rows[: step.valid]):
                x, y = map(float, pred["point"][i])
                result = outcome(item, int(pred["action"][i]), x, y)
                outcomes[item.kind][result] += 1
                ok = result == "hit"
                hits.append(ok)
                tags = groups(item, overlap["frames"][item.record.image])
                counts.update(tags)
                if ok:
                    successes.update(tags)
            clusters.update(step.rows[: step.valid], np.array(hits, np.bool_))
    if counts["all"] != len(tasks):
        raise ValueError("Dropped benchmark items")
    return {
        "screens": clusters.result(),
        "outcomes": outcomes,
        "scores": {k: [successes[k], n] for k, n in counts.items()},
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
    parser.add_argument("--versus", type=Path)
    parser.add_argument("--gcs")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    root = args.root
    overlap = files.read_json(root, "overlap.json")
    engine = predict.load(root / "model", args.snapshot)
    recipe = engine.learner.recipe.resized(args.size)

    def infer(
        archive: zipfile.ZipFile, rows: list[screenspot.Item]
    ) -> types.HostBatch:
        return engine(_inputs(archive, rows, engine, recipe))

    report = evaluate(infer, recipe, root / "screenspot", overlap)
    report.update(
        revision=screenspot.REVISION,
        snapshot=json_io.digest_file(args.snapshot / "manifest.json"),
        overlap=json_io.digest(overlap),
        size=list(recipe.size),
        train_size=list(engine.learner.recipe.size),
    )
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
