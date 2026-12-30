"""Run the encoder and full-model comparisons as separate processes."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from minifield_training.artifacts import files


def _rss_gib(pid: int) -> float:
    """Read Linux resident host memory for just the direct child."""
    status = Path(f"/proc/{pid}/status").read_text(
        encoding="ascii", errors="replace"
    )
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            _, amount, unit = line.split()
            if unit == "kB":
                return int(amount) / 2**20
    raise RuntimeError(f"Missing VmRSS for PID {pid}")


def invoke(name: str, *args: str | Path) -> None:
    """Release the previous XLA executable before running another model."""
    print(f"Starting {name}", *args, flush=True)
    cmd: list[str | Path] = [
        sys.executable,
        "-u",
        "-m",
        f"examples.turn_detection.{name}",
        *args,
    ]
    setting = os.environ.get("TURN_MAX_RSS_GIB")
    if setting is None:
        subprocess.run(cmd, check=True)
        return
    try:
        limit = float(setting)
    except ValueError:
        raise ValueError("Expected a numeric TURN_MAX_RSS_GIB") from None
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("TURN_MAX_RSS_GIB must be finite and positive")
    with subprocess.Popen(cmd) as child:
        try:
            while child.poll() is None:
                try:
                    child.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    pass
                try:
                    rss = _rss_gib(child.pid)
                except (OSError, RuntimeError):
                    if child.poll() is not None:
                        break
                    # Linux may release the address space before waitpid
                    # reports exit. Give teardown time, then retry once.
                    try:
                        child.wait(timeout=5)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    rss = _rss_gib(child.pid)
                if rss > limit:
                    raise MemoryError(
                        f"{name} PID {child.pid} host RSS {rss:.3f} GiB "
                        f"exceeded TURN_MAX_RSS_GIB={limit:g}"
                    )
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, cmd)


def paths(root: Path) -> dict[str, Path]:
    """Keep all four trained runs, including their evaluation trees, apart."""
    runs = root / "checkpoints"
    return {
        "B": runs / "lora/rank-32",
        "C": runs / "lora/rank-64",
        "D": runs / "upper/rank-32",
        "E": runs / "full-sft",
    }


def has_checkpoint(run: Path) -> bool:
    """Trainers with a saved step verify it on restore and skip the probe."""
    return any(
        path.is_file()
        for path in (run / "checkpoints").glob("step-*/manifest.json")
    )


def adapter_selection(run: Path) -> tuple[int, int] | None:
    """Return the selected step and epoch size after adapter reload."""
    if not (run / "adapter/config.json").is_file():
        return None
    files.contained_file(run, "adapter/model.safetensors")
    step = files.read_json(run, "adapter/config.json")["step"]
    if not isinstance(step, int) or isinstance(step, bool):
        raise ValueError("Invalid adapter step")
    sizes = set()
    selected = set()
    with files.contained_file(run, "events.jsonl").open(
        encoding="utf-8"
    ) as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            if "epoch_size" in event:
                sizes.add(int(event["epoch_size"]))
            if "selected_step" in event:
                selected.add(event["selected_step"])
    if not selected:
        return None
    if selected != {step} or len(sizes) != 1:
        raise ValueError("Missing epoch size or inconsistent export event")
    return step, sizes.pop()


def _complete(run: Path, mode: str) -> bool:
    if mode == "full":
        return (run / "selected.json").is_file()
    return adapter_selection(run) is not None


def convert_inputs(model: Path, data: Path, *split: str) -> None:
    """Resume conversion for both training inputs or just the external mels."""
    if "--evaluation-only" in split:
        if (data / "full/manifest.json").exists():
            return
    elif all(
        (data / mode / "manifest.json").is_file() for mode in ("upper", "full")
    ):
        return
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
        *split,
    )


def extend(root: Path, *, platform: str = "tpu") -> None:
    """Probe two updates and resume each schedule from the saved cursor."""
    data = root / "datasets"
    model = root / "models/d1-omni"
    convert_inputs(model, data)
    for run, mode in (("D", "upper"), ("E", "full")):
        dest = paths(root)[run]
        if _complete(dest, mode):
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
        if not has_checkpoint(dest):
            invoke("train", *args, "--trace-phases", "--max-steps", "2")
        invoke("train", *args)
        if not _complete(dest, mode):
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
