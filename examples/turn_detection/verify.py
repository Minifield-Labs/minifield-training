"""Check FP32 parity with a pinned offline reference in separate CPU processes."""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

from examples.turn_detection import parity
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.models.d1_omni import audio
from minifield_training.models.d1_omni import pretrained
from minifield_training.models.d1_omni import text
from minifield_training.strategies import pretrained as loading


def stage_reference(model: Path, destination: Path) -> None:
    """Admit exactly the pinned code and config before enabling custom code."""
    destination.mkdir()
    digests = {}
    for path in model.iterdir():
        if path.suffix in (".py", ".json", ".jinja"):
            content = files.contained_file(model, path.name).read_bytes()
            digests[path.name] = hashlib.sha256(content).hexdigest()
            (destination / path.name).write_bytes(content)
    digest = hashlib.sha256(json_io.canonical(digests).encode()).hexdigest()
    if digest != pretrained.REFERENCE_METADATA_SHA256:
        raise ValueError("Unverified reference code or configuration")
    name = "model.safetensors"
    weights = files.verify(
        model, [files.FileEntry(name, pretrained.BASE.weights_sha256)]
    )[name]
    (destination / name).symlink_to(weights.resolve())


def _reference(model: Path, output: Path) -> None:
    """Measure the release independently, without importing Torch for JAX."""
    with tempfile.TemporaryDirectory() as scratch:
        staged = Path(scratch) / "pinned_d1"
        stage_reference(model, staged)
        os.environ["HF_MODULES_CACHE"] = str(Path(scratch) / "modules")
        # Torch and Transformers 5 run only in this reference process.
        # pylint: disable-next=import-outside-toplevel
        import torch  # type: ignore[import-not-found]

        # pylint: disable-next=import-outside-toplevel
        from transformers import AutoModel

        # pylint: disable-next=import-outside-toplevel
        from transformers import dynamic_module_utils

        original = AutoModel.from_pretrained(
            str(staged),
            trust_remote_code=True,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32,
        ).eval()
        layout = train_model.template(staged)
        # Construct the released extractor directly. Accessing model.engine
        # would fuse projections and allocate another copy of large matrices.
        extractor = dynamic_module_utils.get_class_from_dynamic_module(
            "feature_extraction_lfm3_omni.Lfm3OmniFeatureExtractor",
            str(staged),
            local_files_only=True,
        )
        processor = json.loads(
            (staged / "processor_config.json").read_text(encoding="utf-8")
        )
        oracle = parity.reference(
            torch, original, extractor(**processor["feature_extractor"]), layout
        )
        target = output / "reference.npz"
        np.savez(target, allow_pickle=False, **oracle)
        details = {
            "revision": pretrained.BASE.revision,
            "layout": dataclasses.asdict(layout),
            "sha256": json_io.digest_file(target),
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
        }
        (output / "reference.json").write_text(
            json_io.canonical(details), encoding="utf-8"
        )
        print(f"Saved CPU reference to {target}", flush=True)


def _compare(model: Path, output: Path) -> None:
    """Read the persisted fixture and compare the same towers using JAX."""
    record = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    target = files.verify(
        output, [files.FileEntry("reference.npz", record["sha256"])]
    )
    with np.load(target["reference.npz"], allow_pickle=False) as saved:
        oracle = {key: saved[key] for key in saved.files}
    layout = train_model.template(model)
    if record["revision"] != pretrained.BASE.revision or json_io.canonical(
        record["layout"]
    ) != json_io.canonical(dataclasses.asdict(layout)):
        raise ValueError("Stale d1 revision or answer template")
    weights = loading.load_frozen(
        model,
        pretrained.BASE,
        audio.encoder_shapes()
        | audio.projector_shapes()
        | text.shapes(text.Config()),
        prefixes=(
            "model.audio_encoder.",
            "model.audio_projector.",
            "model.language_model.",
        ),
        dtype=jnp.float32,
    )
    errors = parity.compare(oracle, weights, layout)
    report = json_io.canonical(
        {
            "reference_sha256": record["sha256"],
            "revision": record["revision"],
            "jax": importlib.metadata.version("jax"),
            "max_absolute_error": errors,
        }
    )
    (output / "parity.json").write_text(report, encoding="utf-8")
    print(report, flush=True)


def main() -> None:
    """Choose independent stages or launch both with disjoint model lifetimes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=("reference", "compare", "all"), default="all"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        JAX_PLATFORMS="cpu",
        HF_ENABLE_PARALLEL_LOADING="false",
    )
    # The pinned JAX config updater has no type annotation.
    jax.config.update("jax_platforms", "cpu")  # type: ignore[no-untyped-call]
    if args.stage == "all":
        for stage in ("reference", "compare"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "examples.turn_detection.verify",
                    "--model",
                    str(args.model),
                    "--output",
                    str(args.output),
                    "--stage",
                    stage,
                ],
                check=True,
            )
    elif args.stage == "reference":
        _reference(args.model, args.output)
    else:
        _compare(args.model, args.output)


if __name__ == "__main__":
    main()
