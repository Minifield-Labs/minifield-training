"""Run the fixed experiment matrix in isolated processes."""

import argparse
import json
from pathlib import Path
import re
import tempfile

from examples.turn_detection import challenge
from examples.turn_detection import precision
from examples.turn_detection import replay
from examples.turn_detection import series
from minifield_training.artifacts import files


def first_results(root: Path, *, decoded: bool = False) -> None:
    """Replay the already published baseline and rank-32 test traces."""
    folder = series.paths(root)["B"] / "evaluations"
    target = root / "evaluations" / "replay"
    target.mkdir(exist_ok=True, parents=True)
    for run, name in (("A", "base-test"), ("B", "adapted-test")):
        trace = folder / f"{name}.npz"
        report = replay.trace(trace)
        files.write_json(target / f"{run}.json", report)
        print(run, report["actions"], flush=True)
        if decoded:
            final = replay.trace(trace, decoded=root / "teacher-labels")
            files.write_json(target / f"{run}-decoded.json", final)
            print(run, "decoded", final["actions"], flush=True)


def _teachers(root: Path, runtime: str, *, supplemental: bool = False) -> None:
    extra = root / "datasets" / ("challenge" if supplemental else "independent")
    manifest = json.loads((extra / "raw/manifest.json").read_bytes())
    sources = ("turn",) if supplemental else ("processed", "turn", "v2")
    if not manifest["evaluation_only"] or not all(
        manifest["source_counts"].get(name, 0) for name in sources
    ):
        raise ValueError("Need independent sessions from each source")
    if supplemental and not manifest.get("challenge"):
        raise ValueError("Missing challenge sampling record")
    pin = (root / "teacher-manifest.sha256").read_text(encoding="utf-8").strip()
    if not all(re.fullmatch("[0-9a-f]{64}", s) for s in (pin, runtime)):
        raise ValueError("Invalid manifest or runtime digest")
    common = (
        "--raw",
        extra / "raw",
        "--targets",
        extra / "teacher-labels",
        "--manifest-sha256",
        pin,
        "--runtime-sha256",
        runtime,
        "--evaluation-only",
    )
    model = root / "models/d1-omni"
    if not (extra / "teacher-labels/manifest.json").exists():
        series.invoke(
            "prepare",
            "teacher",
            "--runtime",
            root / f"models/tpu_teacher-{runtime[:12]}.zip",
            "--model",
            root / "models/teacher",
            *common,
        )
    if not (extra / "features/manifest.json").exists():
        series.invoke(
            "prepare",
            "features",
            "--model",
            model,
            "--features",
            extra / "features",
            "--use-onsets",
            *common,
        )
    if not (extra / "full/manifest.json").exists():
        series.invoke(
            "upper_cache",
            "--model",
            model,
            "--raw",
            extra / "raw",
            "--features",
            extra / "features",
            "--upper",
            extra / "upper",
            "--full",
            extra / "full",
            "--evaluation-only",
        )


def _compress(root: Path, platform: str) -> None:
    runs = series.paths(root)
    output = root / "checkpoints/precision"
    args: list[str | Path] = [
        "--model",
        root / "models/d1-omni",
        "--data",
        root / "datasets/full",
        "--output",
        output,
        "--platform",
        platform,
    ]
    for key, mode in (
        ("B", "lora"),
        ("C", "lora"),
        ("D", "upper"),
        ("E", "full"),
    ):
        args.extend(("--candidate", mode, runs[key]))
    for variant in precision.VARIANTS:
        dest = output / variant
        summary = dest / "summary.json"
        if (
            summary.exists()
            and "test" in json.loads(summary.read_bytes())
            and (
                variant != "bf16" or (dest / "evaluations/merge.json").exists()
            )
        ):
            continue
        if (
            variant == "qat-int4"
            and not (dest / "model").exists()
            and not any((dest / "training/checkpoints").glob("step-*"))
        ):
            series.invoke(
                "precision",
                *args,
                "--variant",
                variant,
                "--max-steps",
                "2",
                "--trace-phases",
            )
        series.invoke("precision", *args, "--variant", variant, "--test")


def research(root: Path, runtime: str, *, platform: str = "tpu") -> None:
    """Resume training, precision tests and independent evaluations."""
    first_results(root)
    if not (series.paths(root)["C"] / "adapter/model.safetensors").exists():
        series.invoke(
            "train",
            "--platform",
            platform,
            "--model",
            root / "models/d1-omni",
            "--data",
            root / "datasets/features",
            "--rank",
            "64",
            "--output",
            series.paths(root)["C"],
        )
    series.extend(root, platform=platform)
    _compress(root, platform)
    _teachers(root, runtime)
    for name in (*"ABCDE", *precision.VARIANTS):
        series.invoke(
            "compare_runs",
            "--root",
            root,
            "--platform",
            platform,
            "--variant",
            name,
            "--external",
        )

    series.invoke("report", "--root", root)


def supplemental_test(
    root: Path, runtime: str, *, platform: str = "tpu"
) -> None:
    """Replay the same frozen models on a separate interruption cohort."""
    if not (root / "evaluations/comparison/summary.json").is_file():
        raise ValueError("Publish the main comparison first")
    _teachers(root, runtime, supplemental=True)
    for name in (*"ABCDE", *precision.VARIANTS):
        series.invoke(
            "challenge",
            "--root",
            root,
            "--platform",
            platform,
            "--variant",
            name,
        )
    blocks = challenge.summary(root)
    dest = root / "evaluations/challenge"
    with tempfile.TemporaryDirectory(dir=dest) as temporary:
        report = Path(temporary) / "report.md"
        report.write_text(
            "# Interruption challenge\n\n"
            + "\n\n".join(f"```text\n{block}\n```" for block in blocks)
            + "\n",
            encoding="utf-8",
        )
        report.replace(dest / report.name)
    files.write_json(dest / "summary.json", blocks)


def main() -> None:
    """The replay-only stage uses only existing numerical traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--platform", choices=("tpu", "gpu"), default="tpu")
    tasks = parser.add_mutually_exclusive_group(required=True)
    tasks.add_argument("--runtime-sha256")
    tasks.add_argument("--challenge-sha256")
    tasks.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    if args.replay_only:
        first_results(args.root, decoded=True)
    elif args.challenge_sha256:
        supplemental_test(
            args.root, args.challenge_sha256, platform=args.platform
        )
    else:
        research(args.root, args.runtime_sha256, platform=args.platform)


if __name__ == "__main__":
    main()
