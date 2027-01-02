"""Check explicit desktop actions and pointer hits on fixed targets."""

import argparse
import collections
import dataclasses
from pathlib import Path

import jax
import numpy as np

from examples.skycua import batch
from examples.skycua import compare
from examples.skycua import images
from examples.skycua import learn
from examples.skycua import metrics
from examples.skycua import predict
from examples.skycua import records
from examples.skycua import schedule
from examples.skycua import screenspot
from examples.skycua import stage
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types

_ACTIONS = {
    "click": "Click",
    "right_click": "Right-click",
    "double_click": "Double-click",
}


def prompts(prompt: str) -> dict[str, str]:
    """Keep the original request verbatim in both instruction orders."""
    start, _, query = prompt.partition(": ")
    if not start.startswith("Find (desktop, ") or not query:
        raise ValueError("Expected a desktop grounding query")
    act = start.replace("Find", "Act", 1)
    result = {"find": prompt, "act": f"{act}: {query}"}
    for name, verb in _ACTIONS.items():
        result["before/" + name] = (
            f"{act}: {verb} the following target: {query}"
        )
        result["after/" + name] = f"{act}: Target: {query}\nAction: {verb}"
    return result


def count(
    results: dict[str, metrics.Screens],
    rows: list[records.Record],
    predictions: dict[str, types.HostBatch],
) -> None:
    """Score the requested operation and its target on the same rows."""
    boxes = np.asarray([row.box for row in rows], np.float64)
    start, stop = boxes[:, :2], boxes[:, 2:]
    n = len(rows)
    for name, pred in predictions.items():
        order, _, verb = name.partition("/")
        code = records.ACTIONS.index(verb or "click")
        point = pred["point"][:n]
        if not np.isfinite(point).all():
            raise ValueError("Nonfinite pointer")
        hit = np.asarray(
            ((point >= start) & (point <= stop)).all(axis=1), np.bool_
        )
        op = pred["action"][:n] == code
        results[name + "/box"].update(rows, hit)
        results[name + "/operation"].update(rows, op)
        results[name + "/joint"].update(rows, op & hit)
        if verb and verb != "click":
            reference = predictions[order + "/click"]
            click = reference["action"][:n] == records.ACTIONS.index("click")
            ref = reference["point"][:n]
            located = ((ref >= start) & (ref <= stop)).all(axis=1)
            results[name + "/switch"].update(rows, click & op)
            results[name + "/both"].update(rows, click & op & hit & located)


def evaluate(
    root: Path, engine: predict.Predictor, recipe: learn.Recipe
) -> dict[str, object]:
    """Read only distinct desktop frames and reuse a single vision pass."""
    overlap = files.read_json(root, "overlap.json")
    if (
        overlap["revision"] != screenspot.REVISION
        or overlap["data"] != stage.DATA_REVISION
    ):
        raise ValueError("Wrong overlap report")
    data = root / "screenspot"
    results = collections.defaultdict[str, metrics.Screens](metrics.Screens)
    with screenspot.open_archive(data) as archive:
        tasks = screenspot.questions(data, archive)
        desktop = [
            t
            for t in tasks
            if t.platform == "desktop"
            and "distinct"
            in screenspot.groups(t, overlap["frames"][t.record.image])
        ]
        filenames = {r.record.image: r.filename for r in desktop}
        steps = schedule.batches(
            "grounding", [r.record for r in desktop], recipe.batch_size
        )
        for index, step in enumerate(steps):
            pixels = np.stack(
                [
                    images.canvas(
                        screenspot.load_image(archive, filenames[r.image]),
                        recipe.size,
                    )
                    for r in step.rows
                ]
            )
            encoded = engine.encoder({"pixels": pixels})
            variants = [prompts(r.prompt) for r in step.rows]
            predictions = {}
            for name in variants[0]:
                rendered = [
                    dataclasses.replace(row, prompt=p[name])
                    for row, p in zip(step.rows, variants, strict=True)
                ]
                tokens = batch.pack(rendered, engine.tokenizer, recipe.length)
                if np.any(tokens["lengths"] == recipe.length):
                    raise ValueError("Require room for every question")
                predictions[name] = predict.reprompt(engine, encoded, tokens)
            count(results, step.rows[: step.valid], predictions)
            if (index + 1) % 5 == 0:
                print("VERBS", index + 1, len(steps), flush=True)
    aggregates = {name: group.result() for name, group in results.items()}
    before, after = aggregates["find/box"], aggregates["act/box"]
    return {
        "probe": "desktop-instructions-v1",
        "backend": jax.default_backend(),
        "size": recipe.size,
        "overlap": json_io.digest(overlap),
        "act_minus_find": compare.paired(after, before),
        "counts": {
            k: int(np.asarray(v["hits"]).sum()) for k, v in aggregates.items()
        },
    }


def main() -> None:
    """Write one aggregate report for a restored policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT")
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    model = predict.load(args.root / "model", args.snapshot)
    recipe = model.learner.recipe.resized(args.size)
    result = evaluate(args.root, model, recipe)
    result["snapshot"] = json_io.digest_file(args.snapshot / "manifest.json")
    files.write_json(args.output, result)
    print("INSTRUCTIONS", json_io.canonical(result), flush=True)


if __name__ == "__main__":
    main()
