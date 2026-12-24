"""Build matched upper-layer and full fine-tuning inputs in one encoder pass."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from examples.turn_detection import audio_cache
from examples.turn_detection import prepare
from examples.turn_detection import train_data
from minifield_training.artifacts import files
from minifield_training.core import json_io


def _record(
    path: Path, original: Path, recipe: str
) -> tuple[prepare.Samples, prepare.Arrays]:
    """Bind the waveform and frozen features to the same original recording."""
    with (
        np.load(original, allow_pickle=False) as saved,
        np.load(path, allow_pickle=False) as raw,
    ):
        source, expected, _ = json.loads(saved["identity"].item())
        version, key, digest, _, steps = json.loads(source)
        if (
            version != "turn-v1"
            or key != path.parent.name + "/" + path.name
            or digest != json_io.digest_file(path)
            or expected != recipe
            or steps != len(saved["playing"])
            or not np.array_equal(
                np.asarray(raw["playing"])[:steps], saved["playing"]
            )
        ):
            raise ValueError(f"Recording or encoder mismatch for {path.name}")
        pcm = np.asarray(raw["pcm"])[: 5120 * steps + 240]
        arrays = {
            name: saved[name]
            for name in ("audio", "logits", "playing", "labels")
        }
        return pcm, arrays


def _stage(path: Path, identity: str, arrays: prepare.Arrays) -> str:
    if path.exists():
        cached = prepare.load_session(path, identity)
        if any(not np.array_equal(cached[k], v) for k, v in arrays.items()):
            raise ValueError(f"Cached content mismatch at {path}")
    else:
        prepare.save_session(path, identity, arrays)
    return json_io.digest_file(path)


def run(
    model: Path,
    raw: Path,
    features: Path,
    upper: Path,
    full: Path,
    *,
    evaluation_only: bool = False,
    train_only: bool = False,
) -> None:
    """Check every final feature before admitting either cache."""
    if len({p.resolve() for p in (model, raw, features, upper, full)}) != 5:
        raise ValueError("Expected separate input and output directories")
    sources = train_data.verified_manifest(
        features, evaluation_only=evaluation_only, train_only=train_only
    )
    if train_only and set(
        prepare.session_keys(raw, None, False, train_only=True)
    ) != set(sources):
        raise ValueError("Training cache has different sessions")
    destinations = {"upper": upper, "full": full}
    manifests: dict[str, dict[str, str]] = {"upper": {}, "full": {}}
    for mode, root in destinations.items():
        if (root / "manifest.json").exists() and set(
            train_data.verified_manifest(
                root, evaluation_only=evaluation_only, train_only=train_only
            )
        ) != set(sources):
            raise ValueError(f"Different {mode} inventory")
        paths = (
            train_data.training_files(root)
            if train_only
            else {p.relative_to(root).as_posix() for p in root.glob("*/*.npz")}
        )
        if not paths <= sources.keys():
            raise ValueError(f"Unexpected {mode} sessions")
    base, filters, recipe = prepare.encoder_inputs(model)
    for index, key in enumerate(sorted(sources), 1):
        started = time.monotonic()
        pcm, saved = _record(
            files.contained_file(raw, key), features / key, recipe
        )
        final, lower, mel = audio_cache.stages(base, pcm, filters)
        reference = np.asarray(saved.pop("audio"), dtype=np.float32)
        if not all(
            np.isfinite(x).all() for x in (final, lower, mel, reference)
        ):
            raise ValueError(f"Nonfinite features in {key}")
        np.testing.assert_allclose(
            final, reference, rtol=0, atol=2e-3, equal_nan=False, err_msg=key
        )
        error = float(np.max(np.abs(final - reference)))
        for mode, vectors in (("upper", lower), ("full", mel)):
            identity = json_io.canonical(
                ["turn-inputs-v1", mode, key, sources[key], recipe]
            )
            manifests[mode][key] = _stage(
                destinations[mode] / key,
                identity,
                {**saved, "mode": np.asarray(mode), "audio": vectors},
            )
        print(
            f"{index}/{len(sources)} {len(final)} steps "
            f"max_abs={error:.7g} in {time.monotonic()-started:.2f}s",
            flush=True,
        )
    for mode, root in destinations.items():
        files.write_json(root / "manifest.json", manifests[mode])


def main() -> None:
    """Convert a complete feature inventory on the same accelerator."""
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "raw", "features", "upper", "full"):
        parser.add_argument("--" + flag, required=True, type=Path)
    prepare.cache_flags(parser)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
