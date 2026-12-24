"""Run the encoder and full-model comparisons as separate processes."""

import argparse
from pathlib import Path
import subprocess
import sys


def invoke(name: str, *args: str | Path) -> None:
    """Release the previous XLA executable before running another model."""
    print(f"Starting {name}", *args, flush=True)
    subprocess.run(
        [sys.executable, "-u", "-m", f"examples.turn_detection.{name}", *args],
        check=True,
    )


def paths(root: Path) -> dict[str, Path]:
    """Keep all four trained runs, including their evaluation trees, apart."""
    runs = root / "checkpoints"
    return {
        "B": runs / "lora/rank-32",
        "C": runs / "lora/rank-64",
        "D": runs / "upper/rank-32",
        "E": runs / "full-sft",
    }


def extend(root: Path, *, platform: str = "tpu") -> None:
    """Probe two updates and resume each schedule from the saved cursor."""
    data = root / "datasets"
    model = root / "models/d1-omni"
    if not all(
        (data / mode / "manifest.json").is_file() for mode in ("upper", "full")
    ):
        invoke(
            "upper_cache",
            "--model",
            model,
            "--raw",
            data / "raw",
            "--features",
            data / "features",
            "--upper",
            data / "upper",
            "--full",
            data / "full",
        )
    for run, mode in (("D", "upper"), ("E", "full")):
        dest = paths(root)[run]
        finish = "adapter/model.safetensors" if run == "D" else "selected.json"
        if (dest / finish).is_file():
            print(f"Existing run {run}: {dest}", flush=True)
            continue
        args = (
            "--model",
            model,
            "--data",
            data / mode,
            "--output",
            dest,
            "--mode",
            mode,
            "--rank",
            "32",
            "--rows",
            "1",
            "--platform",
            platform,
        )
        if not any((dest / "checkpoints").glob("step-*")):
            invoke("train", *args, "--trace-phases", "--max-steps", "2")
        invoke("train", *args)
        if not (dest / finish).is_file():
            raise RuntimeError(f"Missing selected checkpoint for {run}")


def main() -> None:
    """Run after the standard pinned notebook preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--platform", choices=("tpu", "gpu"), default="tpu")
    args = parser.parse_args()
    extend(args.root, platform=args.platform)


if __name__ == "__main__":
    main()
