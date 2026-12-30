"""Synthetic turn checkpoints and precision exports for offline tests."""

from pathlib import Path

from minifield_training.artifacts import files
from minifield_training.core import json_io


def write(path: Path, value: object) -> str:
    """Publish fixture metadata and return the digest of the stored bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    files.write_json(path, value)
    return json_io.digest_file(path)


def candidate(
    run: Path, name: str, step: int, f1: float, *, identity: str | None = None
) -> dict[str, object]:
    """Write a selected checkpoint with an independent validation score."""
    record: dict[str, object] = {"step": step}
    if name in ("B", "C", "D", "E", "qat-int4"):
        mode = {"D": "upper", "E": "full"}.get(name, "lora")
        record["name"] = name
    else:
        mode = name
        if mode != "full":
            record["settings"] = {"mode": mode}
    if mode == "full":
        selected: dict[str, object] = {"selected_step": step}
        if identity is not None:
            selected["identity"] = identity
        write(run / "selected.json", selected)
        descriptor = run / f"checkpoints/step-{step:08d}/manifest.json"
    else:
        descriptor = run / "adapter/config.json"
    return {
        "mode": mode,
        "step": step,
        "agreement/macro_f1": f1,
        "checkpoint_sha256": write(descriptor, record),
    }


def packed_summary(root: Path, variant: str, selection: str) -> None:
    """Bind the model manifest and held-out summary to a frozen selection."""
    folder = root / variant
    n = 0 if variant == "bf16" else 80
    coverage = {"quantized_parameters": n, "bf16_parameters": 100 - n}
    digest = write(
        folder / "model/manifest.json",
        {
            "coverage": coverage,
            "metadata": {"variant": variant, "selection_sha256": selection},
            "shards": {"weights": write(folder / "model/weights", {})},
        },
    )
    write(
        folder / "summary.json",
        {
            "variant": variant,
            "compute_weights": "bfloat16",
            "reconstructed_bytes": 200,
            "model_bytes": 250 - n,
            "coverage": coverage,
            "manifest_sha256": digest,
            "agreement/macro_f1": 0.9,
            "agreement/accuracy": 0.93,
            "test": {"agreement/macro_f1": 1.0, "agreement/accuracy": 1.0},
        },
    )
