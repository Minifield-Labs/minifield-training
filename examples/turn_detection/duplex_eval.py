"""Export a continuation and compare clean and room detector replays."""

import argparse
import dataclasses
import functools
import hashlib
from pathlib import Path
import subprocess

import jax
import numpy as np
import numpy.typing as npt

from examples.turn_detection import audio_cache
from examples.turn_detection import compressed
from examples.turn_detection import duplex_data
from examples.turn_detection import duplex_score
from examples.turn_detection import evaluate
from examples.turn_detection import prepare
from examples.turn_detection import rough_audio
from examples.turn_detection import rough_step
from examples.turn_detection import rough_train
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types
from minifield_training.models.d1_omni import text


def export(
    params: types.Parameters,
    output: Path,
    destination: str,
    metadata: dict[str, object],
) -> None:
    """Save inference archives independently of the original optimizer state."""
    for mode in ("bf16", "int8"):
        directory = output / mode
        if not directory.exists():
            compressed.save(directory, params, mode, metadata)
        if files.read_json(directory, "manifest.json")["metadata"] != metadata:
            raise ValueError("Export source changed")
        rough_train.publish(directory, destination + "/" + mode)
        print("EXPORTED", mode)


def playback(
    case: duplex_data.Case, mic: rough_audio.Samples, donor: rough_audio.Samples
) -> None:
    """Replay unrelated prompt audio under both members of a control pair."""
    if case.context is None or donor.size == 0:
        raise ValueError("Expected a playback segment")
    start = duplex_data.playback_start(case.context) * 5120
    speaker = np.zeros_like(mic)
    speaker[start:] = np.resize(donor, speaker[start:].size)
    key = hashlib.sha256(f"room2:{case.task}:{case.sample}".encode()).digest()
    rough_audio.simulate_room(
        mic, speaker, np.random.default_rng(int.from_bytes(key))
    )


def records(
    clips: list[duplex_data.Case], bank: npt.ArrayLike, *, room: bool
) -> list[train_data.Window]:
    """Prepare public inputs or a separate fixed room stress test."""
    rows = []
    donors = [c for c in clips if c.clean] if room else []
    for index, case in enumerate(clips):
        mic, flags = duplex_data.inputs(case)
        if room:
            other = donors[
                (
                    int.from_bytes(
                        hashlib.sha256(case.sample.encode()).digest()
                    )
                    % len(donors)
                )
            ]
            if other.sample == case.sample:
                other = next(x for x in donors if x.sample != case.sample)
            wave, _ = duplex_data.inputs(other)
            playback(case, mic, wave[: int((other.context or 0) * 16000)])
        rows.extend(
            train_data.windows(
                str(index),
                audio_cache.mels(mic, bank),
                flags,
                np.zeros((len(flags), 8), np.float32),
                np.full(len(flags), -1, np.int32),
                steps=32,
                context=8,
                mode="full",
            )
        )
    return rows


def replay(
    clips: list[duplex_data.Case],
    rows: list[train_data.Window],
    evaluator: evaluate.Evaluator,
    models: dict[str, types.Parameters],
    suffix: str,
    destination: str,
) -> None:
    """Score the same fresh, unpadded decision times for every model."""
    _, offsets, *_ = evaluate.timeline(rows)
    if len(offsets) != len(clips) + 1 or (
        suffix == "public" and len(clips) == 1388 and offsets[-1] != 69788
    ):
        raise ValueError("Unexpected clip or interval count")
    for name, weights in models.items():
        labels = evaluator.logits(rows, weights).argmax(axis=1)
        predictions = [a.tolist() for a in np.split(labels, offsets[1:-1])]
        summary = duplex_score.score(clips, predictions)
        path = evaluator.directory / f"{name}-{suffix}.json"
        files.write_json(
            path,
            {
                "scores": summary,
                "frames": len(labels),
                "clips": len(clips),
                "predictions": predictions,
            },
        )
        rough_train.publish(path, destination)
        print("SCORED", name, suffix, summary)


def main() -> None:
    """Compare the original checkpoint and two precision variants of B."""
    parser = argparse.ArgumentParser()
    for flag in ("baseline", "checkpoint", "model", "output", "benchmark"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--available", action="store_true")
    args = parser.parse_args()
    if jax.default_backend() != "tpu" or jax.device_count() != 1:
        raise RuntimeError("Expected one TPU")
    cfg = text.Config()
    layout = train_model.template(args.model)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    meta: dict[str, object] = {
        "source": json_io.digest_file(args.checkpoint / "manifest.json"),
        "baseline": json_io.digest_file(args.baseline / "manifest.json"),
        "revision": revision,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    target = rough_step.weights(args.checkpoint)
    export(target, args.output, args.destination, meta)
    recipe = args.output / "detector.json"
    files.write_json(
        recipe,
        {
            **meta,
            "template": dataclasses.asdict(layout),
            "states": list(train_model.STATES),
            "rate": 16000,
            "step": 5120,
            "lookahead": 240,
            "context": 8,
            "steps": 32,
            "config": dataclasses.asdict(cfg),
        },
    )
    rough_train.publish(recipe, args.destination)
    models = {
        "B": target,
        "A": rough_step.weights(args.baseline),
        "B-int8": compressed.load(args.output / "int8", target, "int8"),
    }
    predict = jax.jit(
        functools.partial(train_model.full_forward, cfg, layout, scan=True)
    )
    evaluator = evaluate.Evaluator(
        predict, {}, train_data.batches(8, 40, 768, mode="full"), args.output
    )
    clips = duplex_data.cases(args.benchmark, available=args.available)
    bank, _ = prepare.mel_inputs()
    for mode in ("public", "room"):
        subset = (
            clips
            if mode == "public"
            else [c for c in clips if c.version == "v1.5"]
        )
        if not subset:
            continue
        rows = records(subset, bank, room=mode == "room")
        replay(subset, rows, evaluator, models, mode, args.destination)
        del rows
    print("COMPLETE")


if __name__ == "__main__":
    main()
