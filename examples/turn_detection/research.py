"""Run the fixed experiment matrix in isolated processes."""

import argparse
import json
from pathlib import Path
import tempfile

from examples.turn_detection import challenge
from examples.turn_detection import compare_runs
from examples.turn_detection import expand_cache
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
        trace = replay.load(folder / f"{name}.npz")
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
    pin = expand_cache.manifest_pin(root / "teacher-manifest.sha256", runtime)
    expand_cache.prepare_cohort(root, extra, pin, runtime, train_only=False)


def research(root: Path, runtime: str, *, platform: str = "tpu") -> None:
    """Resume training, precision tests and independent evaluations."""
    first_results(root)
    runs = series.paths(root)
    if series.adapter_selection(runs["C"]) is None:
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
            runs["C"],
        )
    series.extend(root, platform=platform)
    candidates = [(mode, runs[k]) for k, mode in compare_runs.TRAINED.items()]
    for variant in precision.VARIANTS:
        precision.run_test(
            root / "models/d1-omni",
            root / "datasets/full",
            root / "checkpoints/precision",
            candidates,
            variant,
            platform=platform,
        )
    _teachers(root, runtime)
    for name in compare_runs.VARIANTS:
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
    for name in compare_runs.VARIANTS:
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
