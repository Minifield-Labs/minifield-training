"""Measure whether the previous planner's instructions change D1's decision."""

import argparse
import collections
import contextlib
import dataclasses
import json
from pathlib import Path

import jax
import numpy as np
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from examples.skycua import batch
from examples.skycua import compare
from examples.skycua import loader
from examples.skycua import metrics
from examples.skycua import predict
from examples.skycua import records
from examples.skycua import schedule
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types


def pairs(data: Path) -> list[tuple[records.Record, records.Record]]:
    """Render each planned turn twice from the very same collaboration row."""
    results = []
    path = files.contained_file(data, "collaboration/validation.jsonl")
    with path.open("rb") as stream:
        for line in stream:
            raw = json_io.object_map(json.loads(line))
            visible = records.parse("collaboration", raw)
            if visible.has_plan:
                hidden = records.parse("action", raw)
                if not visible.prompt.startswith(hidden.prompt + "\nPlan: "):
                    raise ValueError(
                        "The plan must be the only prompt difference"
                    )
                results.append((visible, hidden))
    return results


def foils(
    matched: list[tuple[records.Record, records.Record]],
    tokenizer: Tokenizer,
    length: int,
) -> list[records.Record]:
    """Swap only the final plan, matching token count before truncation."""
    prompts = [(r.image, r.prompt[len(base.prompt) :]) for r, base in matched]
    output = []
    for i, (row, base) in enumerate(matched):
        original = tokenizer.encode(row.prompt, add_special_tokens=False).ids
        eligible = base
        if len(original) <= length:
            for image, suffix in prompts[i + 1 :] + prompts[:i]:
                if image == row.image or suffix == prompts[i][1]:
                    continue
                prompt = base.prompt + suffix
                ids = tokenizer.encode(prompt, add_special_tokens=False).ids
                if len(ids) == len(original) and ids != original:
                    eligible = dataclasses.replace(
                        base, prompt=prompt, text=None, has_plan=True
                    )
                    break
        output.append(eligible)
    return output


def update(
    scores: dict[str, metrics.Screens],
    pred: types.HostBatch,
    labels: types.HostBatch,
    rows: list[records.Record],
) -> None:
    """Score identical operation and location labels for all 3 inputs."""
    valid = labels["valid"].astype(bool)
    spatial = valid & (labels["point"] >= 0).all(axis=1)
    report = metrics.Report()
    hit = report.update_grounding(pred, labels)
    location = report.update_grounding(
        dict(pred, action=labels["action"]), labels
    )
    for name, mask, success in (
        ("operation", valid, pred["action"] == labels["action"]),
        ("target", spatial, location),
        ("joint", valid, hit),
    ):
        scores[name].update(
            [rows[i] for i in np.flatnonzero(mask)], success[mask]
        )


def evaluate(data: Path, engine: predict.Predictor) -> dict[str, object]:
    """Reuse image features and pair original queries by screenshot."""
    matched = pairs(data)
    if len(matched) != 100:
        raise ValueError("Expected 100 collaboration examples with a plan")
    recipe = engine.learner.recipe
    tokenizer = engine.tokenizer
    visible, hidden = zip(*matched, strict=True)
    swapped = foils(matched, tokenizer, recipe.length)
    seen, omitted, changed = (
        schedule.batches("collaboration", list(rows), recipe.batch_size)
        for rows in (visible, hidden, swapped)
    )
    streams = loader.stream(
        seen, data, tokenizer, recipe.length, recipe.height, recipe.width, 2
    )
    counts = {
        k: collections.defaultdict[str, metrics.Screens](metrics.Screens)
        for k in ("original", "removed", "eligible", "swapped")
    }
    with contextlib.closing(streams):
        for step, other, foil, host in zip(
            seen, omitted, changed, streams, strict=True
        ):
            encoded = engine.encoder(host)
            valid = host["valid"] & np.array([r.has_plan for r in foil.rows])
            subset = dict(host, valid=valid)
            for name, group in (
                ("original", step),
                ("removed", other),
                ("swapped", foil),
            ):
                tokens = (
                    host
                    if group is step
                    else batch.pack(group.rows, tokenizer, recipe.length)
                )
                inputs = {
                    "grid": encoded["grid"],
                    "images": encoded["images"],
                    "ids": jax.device_put(tokens["ids"]),
                    "lengths": jax.device_put(tokens["lengths"]),
                }
                pred = jax.device_get(
                    engine.learner.predict(engine.params, engine.base, inputs)
                )
                update(
                    counts[name],
                    pred,
                    subset if name == "swapped" else host,
                    step.rows,
                )
                if name == "original":
                    update(counts["eligible"], pred, subset, step.rows)
    return {
        "size": recipe.size,
        "backend": jax.default_backend(),
        "truncated": sum(
            len(tokenizer.encode(r.prompt, add_special_tokens=False).ids)
            > recipe.length
            for r in visible
        ),
        "effects": {
            f"{variant}_{k}": compare.paired(
                v.result(), counts[variant][k].result()
            )
            for name, variant in (
                ("original", "removed"),
                ("eligible", "swapped"),
            )
            for k, v in counts[name].items()
            if len(np.asarray(v.result()["counts"])) >= 2
        },
    }


def main() -> None:
    """Read a held-out split and produce aggregate paired differences."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    engine = predict.load(args.root / "model", args.snapshot)
    result = evaluate(args.root / "data", engine)
    result["snapshot"] = json_io.digest_file(args.snapshot / "manifest.json")
    files.write_json(args.output, result)
    print("PLANS", json_io.canonical(result), flush=True)


if __name__ == "__main__":
    main()
