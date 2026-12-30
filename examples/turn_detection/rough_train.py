"""Continue the packed BF16 turn model while paired audio arrives."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import time

import jax
import numpy as np

from examples.turn_detection import full_blocks
from examples.turn_detection import full_gradient
from examples.turn_detection import full_state
from examples.turn_detection import onset_training
from examples.turn_detection import prepare
from examples.turn_detection import rough_audio
from examples.turn_detection import rough_step
from examples.turn_detection import train_data
from examples.turn_detection import train_full
from examples.turn_detection import train_model
from minifield_training.core import json_io
from minifield_training.models.d1_omni import text


def inventory(root: Path) -> tuple[dict[str, int], tuple[float, ...]]:
    """Count fresh windows and class frequencies from the small label files."""
    folder = root / "teacher-labels"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    counts = np.zeros(8, dtype=np.int64)
    sizes = {}
    for key in sorted(manifest):
        name = Path(key).name
        if key != "train/" + name:
            raise ValueError("Training split required")
        with np.load(folder / key) as source:
            logits = source["logits"]
            sizes[name] = math.ceil(len(logits) / 32)
            counts += np.bincount(logits.argmax(1), minlength=8)
    if not sizes or any(rough_audio.partner(k) not in sizes for k in sizes):
        raise ValueError("Both microphones are required")
    return sizes, train_data.class_weights(counts)


def order(root: Path, sizes: dict[str, int]) -> list[str]:
    """Start with complete pairs and follow the incoming filename order."""
    ready = {p.name for p in (root / "raw/train").glob("*.npz")}
    pairs = sorted(k for k in sizes if not k.endswith("--1.npz"))
    available = [
        k for k in pairs if k in ready and rough_audio.partner(k) in ready
    ]
    np.random.default_rng(43).shuffle(available)
    waiting = sorted(set(pairs).difference(available))
    return [k for a in available + waiting for k in (a, rough_audio.partner(a))]


def publish(source: Path, destination: str) -> None:
    """Keep checkpoint manifests behind the data they commit."""
    if source.is_dir():
        subprocess.run(
            [
                "gcloud",
                "storage",
                "cp",
                "--no-clobber",
                *map(str, sorted(source.glob("*.safetensors"))),
                destination + "/",
            ],
            check=True,
        )
        source = source / "manifest.json"
    subprocess.run(
        [
            "gcloud",
            "storage",
            "cp",
            "--no-clobber",
            str(source),
            destination + "/" + source.name,
        ],
        check=True,
    )


def main() -> None:
    """Train one pass with fresh moments and a reproducible block order."""
    parser = argparse.ArgumentParser()
    for flag in ("data", "checkpoint", "model", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--training-cues", type=Path)
    parser.add_argument(
        "--background",
        action="store_true",
        help="Mix a quieter training conversation into one side of each pair",
    )
    args = parser.parse_args()
    if jax.default_backend() != "tpu" or jax.device_count() != 1:
        raise RuntimeError("Expected one TPU")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    print("TPU", jax.devices()[0].device_kind, revision)
    sizes, balance = inventory(args.data)
    labels: onset_training.Labels = {}
    if args.training_cues:
        labels = onset_training.align(args.data, args.training_cues)
        sizes = onset_training.subset(sizes, labels, 43)
    total = math.ceil(sum(sizes.values()) / 8)
    config = args.output / "run.json"
    names = (
        json.loads(config.read_bytes())["order"]
        if config.exists()
        else order(args.data, sizes)
    )
    if sorted(names) != sorted(sizes):
        raise ValueError("Changed training membership")
    donors = rough_audio.background_plan(names, 43) if args.background else {}
    if donors and any(
        not (args.data / "raw/train" / name).is_file() for name in names
    ):
        raise ValueError("Complete the training audio cache before mixing")
    bank, recipe = prepare.mel_inputs()
    identity = train_full.bind_recipe(
        args.output,
        {
            "revision": revision,
            "order": names,
            "background": donors,
            "class_weights": balance,
            "labels": json_io.digest_file(
                args.data / "teacher-labels/manifest.json"
            ),
            "source": json_io.digest_file(args.checkpoint / "manifest.json"),
            "seed": 43,
            "peak": 2e-6,
            "rows": 8,
            "steps": 32,
            "context": 8,
            "mel": recipe,
            "updates": total,
            **(
                {"onsets": onset_training.recipe(args.training_cues)}
                if labels
                else {}
            ),
        },
    )
    publish(config, args.destination)
    print("PLAN", len(names), total, balance, identity)
    state = rough_step.initialize(args.checkpoint)
    checkpoints = args.output / "checkpoints"
    step = full_state.latest(checkpoints)
    if step:
        state = full_state.restore(checkpoints, state, step, identity)
    gradient = full_gradient.build(
        text.Config(),
        train_model.template(args.model),
        balance,
        label_weight=onset_training.LABEL_WEIGHT if labels else 1.0,
    )

    def load(keys: list[str]) -> list[train_data.Window]:
        rows = []
        for key in keys:
            while not all(
                (args.data / "raw/train" / k).is_file()
                for k in (key, rough_audio.partner(key))
            ):
                time.sleep(5)
            part = rough_audio.windows(
                args.data,
                key,
                bank,
                43,
                donor=donors.get(key),
                labels=labels.get(key),
            )
            if key in labels:
                part = onset_training.repeat(part)
            if len(part) != sizes[key]:
                raise ValueError("Unexpected window count")
            rows.extend(part)
        return rows

    groups = (names[i : i + 16] for i in range(0, len(names), 16))
    batches = train_data.batches(8, 40, 768, mode="full")
    started = time.monotonic()
    for update in full_blocks.block_updates(
        batches, 43, step, None, groups, sizes, load
    ):
        batch = {key: value[0] for key, value in update.microbatches.items()}
        if step == 0:
            print("GRADIENT", batch["audio"].shape)
        state, loss, rate = rough_step.advance(
            state, gradient, batch, step, total
        )
        step += 1
        if step <= 3 or step % 50 == 0 or step == total:
            print(
                "UPDATE", step, loss, rate, round(time.monotonic() - started, 2)
            )
        if step == 100 or step % 2000 == 0 or step == total:
            path = full_state.save(checkpoints, state, step, identity)
            publish(path, args.destination + "/checkpoints/" + path.name)
            print("SAVED", step)
    if step != total:
        raise RuntimeError("Incomplete epoch")


if __name__ == "__main__":
    main()
