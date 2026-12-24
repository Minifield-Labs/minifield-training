"""Cache streaming teacher outputs and d1 features in separate runtimes."""

import argparse
from collections.abc import Callable
import dataclasses
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from examples.turn_detection import audio_cache
from examples.turn_detection import extra_corpora
from examples.turn_detection import train_data
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import pretrained
from minifield_training.strategies import pretrained as loading

type Samples = npt.NDArray[np.float32]
type Arrays = dict[str, npt.NDArray[np.generic]]
type Encoder = Callable[[Samples], Samples]


@dataclasses.dataclass(frozen=True)
class Session:
    """A single speaker perspective and the exact supervised horizon."""

    key: str
    pcm: Samples
    playing: npt.NDArray[np.bool_]
    labels: npt.NDArray[np.int32]
    identity: str


def session_keys(
    raw: Path,
    limit: int | None,
    evaluation_only: bool,
    *,
    train_only: bool = False,
) -> list[str]:
    """Check split policy and raw inventory before starting inference."""
    splits = train_data.cache_splits(
        evaluation_only=evaluation_only, train_only=train_only
    )
    manifest = files.contained_file(raw, "manifest.json")
    index = json.loads(manifest.read_text(encoding="utf-8"))
    if index.get("evaluation_only", False) != evaluation_only:
        raise ValueError("Recording cache has a different evaluation policy")
    if index.get("training_only", False) is not train_only:
        raise ValueError("Recording cache has a different training policy")
    records = index["sessions"]
    if train_only and any(
        row["split"] != "train" or not row["playing_steps"]
        for row in records.values()
    ):
        raise ValueError("Expected training recordings only")
    if evaluation_only and any(
        row["split"] != "test" for row in records.values()
    ):
        raise ValueError("Expected held-out recordings only")
    expected = sorted(
        str(record["split"]) + "/" + name + ".npz"
        for record in records.values()
        for name in record["playing_steps"]
    )
    selected = []
    for split in splits:
        keys = sorted(
            f"{split}/{path.name}" for path in (raw / split).glob("*.npz")
        )
        if not keys:
            raise ValueError(f"Empty raw split: {split}")
        selected.extend(keys[:limit])
    if (
        sorted(path.relative_to(raw).as_posix() for path in raw.glob("*/*.npz"))
        != expected
    ):
        raise ValueError("Raw cache does not match the corpus manifest")
    if train_only:
        hashes = json_io.object_map(index.get("raw_files"))
        files.verify(
            raw,
            (
                files.FileEntry(key, str(digest))
                for key, digest in hashes.items()
            ),
            expected_paths=train_data.training_files(raw),
        )
    return selected


def session_identity(key: str, digest: str, pin: str, steps: int) -> str:
    """Bind the final cache key, PCM archive, teacher and complete horizon."""
    return json_io.canonical(["turn-v1", key, digest, pin, steps])


def read_session(
    raw: Path,
    key: str,
    steps: int | None,
    pin: str,
    *,
    expected_sha256: str | None = None,
    flat: bool = False,
) -> Session:
    """Read one perspective, keeping its final key during flat staging."""
    if flat and (not expected_sha256 or key != "train/" + Path(key).name):
        raise ValueError("Expected a hashed staged training stream")
    path = files.contained_file(raw, Path(key).name if flat else key)
    source: Path | io.BytesIO = path
    if expected_sha256 is not None:
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"Raw SHA-256 mismatch for {key}")
        source = io.BytesIO(payload)
    else:
        digest = json_io.digest_file(path)
    with np.load(source, allow_pickle=False) as archive:
        wave = np.asarray(archive["pcm"])
        playing = np.asarray(archive["playing"])
        labels = archive.get("labels", np.full(playing.size, -1, np.int32))
    if (
        wave.dtype != np.float32
        or wave.shape != (5120 * playing.size + 240,)
        or not np.isfinite(wave).all()
        or playing.dtype != np.bool_
        or playing.ndim != 1
        or not playing.size
        or labels.dtype != np.int32
        or labels.shape != playing.shape
        or np.any((labels < -1) | (labels > 7))
    ):
        raise ValueError(f"Invalid recording: {key}")
    count = min(steps or playing.size, playing.size)
    identity = session_identity(key, digest, pin, count)
    return Session(
        key,
        wave[: count * 5120 + 240],
        playing[:count],
        labels[:count],
        identity,
    )


def infer(engine: Any, session: Session) -> Arrays:
    """Start each session fresh, preserving automatic context resets."""
    engine.reset()
    order = tuple(engine.turn_names)
    if len(set(order)) != 8 or len(order) != 8:
        raise ValueError("Expected eight distinct turn states")
    rows = list(engine.infer_session(session.pcm, session.playing))
    if len(rows) != len(session.playing) or any(
        row.chunk != index for index, row in enumerate(rows)
    ):
        raise ValueError("Teacher output lost stream alignment")
    logits = np.asarray([row.logits for row in rows], dtype=np.float32)
    if logits.shape != (len(rows), 8) or not np.isfinite(logits).all():
        raise ValueError("Invalid teacher logits")
    return {
        "logits": logits,
        "aggregated": np.asarray(
            [order.index(row.aggregated_token) for row in rows], np.int32
        ),
        "decoded": np.asarray(
            [order.index(row.decoded_token) for row in rows], np.int32
        ),
        "ctx_chunk": np.asarray([row.ctx_chunk for row in rows], np.int32),
        "reset_reason": np.asarray(
            [row.reset_due.reason if row.reset_due else "" for row in rows]
        ),
        "reset_prefix": np.asarray(
            [
                order.index(row.reset_due.prefix) if row.reset_due else -1
                for row in rows
            ],
            np.int32,
        ),
    }


def load_teacher(
    model: Path,
    pin: str,
    archive: Path,
    digest: str,
    *,
    report: Path | None = None,
) -> Any:
    """Load the reviewed TPU implementation from a verified local copy."""
    payload = archive.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Unverified teacher implementation")
    with tempfile.TemporaryDirectory() as scratch:
        package = Path(scratch) / "runtime.zip"
        package.write_bytes(payload)
        sys.path.insert(0, str(package))
        try:
            # Only this CLI process loads the private experiment package.
            # pylint: disable-next=import-outside-toplevel,import-error
            from tpu_teacher import engine  # type: ignore[import-not-found]

            if not str(engine.__file__).startswith(str(package) + "/"):
                raise ValueError("Expected the verified teacher package")
            return engine.create(model, pin, report=report)
        finally:
            sys.path.pop(0)


def mel_inputs() -> tuple[Samples, str]:
    """Construct the pinned filter bank without loading any model weights."""
    # Resolve the installed filter implementation only in the feature runtime.
    # pylint: disable-next=import-outside-toplevel
    from transformers import audio_utils

    filters = audio_utils.mel_filter_bank(
        201, 128, 0.0, 8000.0, 16000, norm="slaney", mel_scale="slaney"
    ).astype(np.float32)
    recipe = json_io.canonical(
        [
            "d1-fp32-v1",
            pretrained.BASE.weights_sha256,
            hashlib.sha256(filters.tobytes()).hexdigest(),
        ]
    )
    return filters, recipe


def encoder_inputs(model: Path) -> tuple[types.Parameters, Samples, str]:
    """Load verified audio weights and the exact Slaney filter recipe."""
    filters, recipe = mel_inputs()
    base = loading.load_frozen(
        model,
        pretrained.BASE,
        audio.encoder_shapes(),
        prefixes=("model.audio_encoder.",),
        dtype=jnp.float32,
    )
    return base, filters, recipe


def _encoder(model: Path) -> tuple[Encoder, str]:
    base, filters, recipe = encoder_inputs(model)
    return lambda wave: audio_cache.extract(base, wave, filters), recipe


def load_session(path: Path, identity: str) -> Arrays:
    """Reject a partial cache built from a different session or recipe."""
    with np.load(path, allow_pickle=False) as archive:
        if archive["identity"].item() != identity:
            raise ValueError(
                f"Cache inputs changed: {path}. Use a new directory."
            )
        return {
            name: archive[name] for name in archive.files if name != "identity"
        }


def save_session(path: Path, identity: str, arrays: Arrays) -> None:
    """Stage one session next to its destination for atomic publication."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        np.savez(
            staged, identity=np.asarray(identity), allow_pickle=False, **arrays
        )
        staged.replace(path)


def run(
    raw: Path,
    targets: Path,
    pin: str,
    *,
    engine: Any = None,
    features: Path | None = None,
    encode: Encoder | None = None,
    recipe: str = "",
    limit: int | None = None,
    steps: int | None = None,
    evaluation_only: bool = False,
    train_only: bool = False,
    use_onsets: bool = False,
) -> None:
    """Publish one completed session at a time, then the whole inventory."""
    if (limit is not None and limit < 1) or (steps is not None and steps < 1):
        raise ValueError("Smoke limits must be positive")
    keys = session_keys(raw, limit, evaluation_only, train_only=train_only)
    revised = {}
    if use_onsets:
        if not evaluation_only or features is None or steps or limit:
            raise ValueError("Onsets require a complete evaluation feature run")
        revised = extra_corpora.onsets(raw.parent, verify_raw=True)
        if {Path(key).stem for key in keys} != set(revised):
            raise ValueError("Onset and recording inventories differ")
    destination = features or targets
    if len({raw.resolve(), targets.resolve(), destination.resolve()}) != (
        3 if features else 2
    ):
        raise ValueError("Use distinct cache directories")
    if features:
        if encode is None or not recipe:
            raise ValueError("Feature extraction requires a versioned encoder")
        hashes = train_data.verified_manifest(
            targets, evaluation_only=evaluation_only, train_only=train_only
        )
        if set(hashes) != set(keys):
            raise ValueError("Teacher cache has different sessions")
    elif engine is None:
        raise ValueError("Teacher inference requires a streaming engine")
    if (destination / "manifest.json").exists():
        previous = train_data.verified_manifest(
            destination, evaluation_only=evaluation_only, train_only=train_only
        )
        if set(previous) != set(keys):
            raise ValueError("Completed cache has different sessions")
    if train_only and not train_data.training_files(destination).issubset(keys):
        raise ValueError("Unexpected sessions in the output cache")
    completed = {}
    for number, key in enumerate(keys, 1):
        start = time.monotonic()
        session = read_session(raw, key, steps, pin)
        path = destination / key
        identity = session.identity
        if features:
            supervision = hashes[key]
            if use_onsets:
                labels = revised[path.stem]
                if labels.shape != session.playing.shape or np.any(
                    (labels != -1) & ~session.playing
                ):
                    raise ValueError("Onset timeline differs from playback")
                session = dataclasses.replace(session, labels=labels)
                supervision = [hashes[key], "onsets", labels.tolist()]
            identity = json_io.canonical([identity, recipe, supervision])
        if path.exists():
            load_session(files.contained_file(destination, key), identity)
            status = "reused"
        else:
            if encode:
                target = load_session(targets / key, session.identity)
                vectors = encode(session.pcm)
                if (
                    vectors.shape != (session.playing.size, 4, 768)
                    or not np.isfinite(vectors).all()
                ):
                    raise ValueError(f"Invalid d1 features: {key}")
                arrays: Arrays = dict(
                    audio=vectors,
                    playing=session.playing,
                    logits=target["logits"],
                    labels=session.labels,
                )
            else:
                arrays = infer(engine, session)
            save_session(path, identity, arrays)
            status = "written"
        completed[key] = json_io.digest_file(path)
        print(
            f"{number}/{len(keys)} {session.playing.size} steps {status} "
            f"in {time.monotonic() - start:.2f}s",
            flush=True,
        )
    if set(completed) != {
        file.relative_to(destination).as_posix()
        for file in destination.glob("*/*.npz")
    }:
        raise ValueError("Unexpected sessions in the output cache")
    files.write_json(destination / "manifest.json", completed)


def cache_flags(parser: argparse.ArgumentParser) -> None:
    """Select at most one restricted cache policy."""
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--evaluation-only", action="store_true")
    split.add_argument("--train-only", action="store_true")


def main() -> None:
    """Run only the selected stage on its assigned runtime."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("teacher", "features"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--runtime-sha256", required=True)
    parser.add_argument("--features", type=Path)
    cache_flags(parser)
    parser.add_argument("--use-onsets", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if (args.stage == "features") != bool(args.features):
        parser.error("--features is required only for the features stage")
    encode, recipe = _encoder(args.model) if args.features else (None, "")
    if bool(args.runtime) == bool(args.features):
        parser.error("Only teacher inference requires --runtime")
    engine = None
    if args.runtime:
        engine = load_teacher(
            args.model,
            args.manifest_sha256,
            args.runtime,
            args.runtime_sha256,
            report=args.targets / "parity.json",
        )
        print(json_io.canonical(engine.report), flush=True)
    identity = json_io.canonical(
        [args.manifest_sha256, args.runtime_sha256, "tpu-v1"]
    )
    run(
        args.raw,
        args.targets,
        identity,
        engine=engine,
        features=args.features,
        encode=encode,
        recipe=recipe,
        limit=args.limit,
        steps=args.steps,
        evaluation_only=args.evaluation_only,
        train_only=args.train_only,
        use_onsets=args.use_onsets,
    )


if __name__ == "__main__":
    main()
