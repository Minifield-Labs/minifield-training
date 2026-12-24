"""Freeze one challenger on validation, then score it outside the main suite."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from examples.turn_detection import challenge
from examples.turn_detection import compare_runs
from examples.turn_detection import decisions
from examples.turn_detection import independent
from examples.turn_detection import merge_check
from examples.turn_detection import precision
from examples.turn_detection import replay
from examples.turn_detection import series
from examples.turn_detection import train_data
from examples.turn_detection import tuning
from examples.turn_detection import validation
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.engine import training_run

type Record = dict[str, Any]
_REPORT = "evaluations/tuning/finalist"
_PACKED = "checkpoints/tuning/finalist/precision"
_VARIANTS = ("native", "bf16", "int4", "qat-int4")
_F1 = "agreement/macro_f1"


def _read(root: Path, key: str) -> Record:
    return json_io.object_map(
        json.loads(files.contained_file(root, key).read_bytes())
    )


def _inventory(root: Path) -> str:
    payload = json_io.canonical(_read(root, "manifest.json")).encode()
    return hashlib.sha256(payload).hexdigest()


def _original(root: Path) -> tuple[Path, list[Path], list[Record]]:
    """Bind B through E to the original validation selection descriptors."""
    matrix = _read(root, "checkpoints/precision/selection.json")
    if matrix["data_sha256"] != _inventory(root / "datasets/full"):
        raise ValueError("Original mel cache changed")
    candidates = matrix["candidates"]
    if matrix["selected"] != max(candidates, key=lambda c: c[_F1]):
        raise ValueError("Original precision selection changed")
    runs = series.paths(root)
    traces = []
    for name, entry in zip("BCDE", candidates, strict=True):
        step = entry["step"]
        run = runs[name]
        if name == "E":
            selected = _read(run, "selected.json")["selected_step"]
            descriptor = f"checkpoints/step-{step:08d}/manifest.json"
        else:
            descriptor = "adapter/config.json"
            selected = _read(run, descriptor)["step"]
        mode = {"D": "upper", "E": "full"}.get(name, "lora")
        if (
            selected != step
            or entry["mode"] != mode
            or json_io.digest_file(files.contained_file(run, descriptor))
            != entry["checkpoint_sha256"]
        ):
            raise ValueError(f"Original checkpoint changed for {name}")
        traces.append(
            files.contained_file(run, f"evaluations/validation-{step:08d}.npz")
        )
    base = files.contained_file(runs["B"], "evaluations/base-validation.npz")
    return base, traces, candidates


def freeze(
    root: Path,
    names: list[str],
    revision: str,
    *,
    combined: Path | None = None,
    platform: str = "tpu",
) -> Record:
    """Verify completed trials, then rank only their validation predictions."""
    tuning.tune(
        root,
        names,
        revision,
        combined=combined,
        platform=platform,
        verify_only=True,
    )
    base, traces, original = _original(root)
    receipts = {}
    for name in names:
        receipt = files.contained_file(root, f"evaluations/tuning/{name}.json")
        receipts[name] = json_io.digest_file(receipt)
        step = json.loads(receipt.read_bytes())["export"]["selected_step"]
        prefix = f"checkpoints/tuning/{name}/evaluations"
        key = f"{prefix}/validation-{step:08d}.npz"
        traces.append(files.contained_file(root, key))
    paired = validation.compare(base, traces)
    entries = [paired["reference"], *paired["candidates"]]
    scores = {
        name: {"sha256": e["sha256"], _F1: e["agreement"]["macro_f1"]}
        for name, e in zip([*"ABCDE", *names], entries, strict=True)
    }
    baseline = _read(
        series.paths(root)["B"], "evaluations/base-validation.json"
    )
    if scores["A"][_F1] != baseline[_F1] or any(
        scores[k][_F1] != c[_F1] for k, c in zip("BCDE", original, strict=True)
    ):
        raise ValueError("Original validation F1 changed")
    ranking = sorted(scores, key=lambda k: scores[k][_F1], reverse=True)
    winner = next(name for name in ranking if name in names)
    _, data = _paths(root, winner, combined)
    result = {
        "format": "minifield.turn-finalist/1",
        "revision": revision,
        "platform": platform,
        "trials": names,
        "receipts": receipts,
        "timeline_sha256": paired["timeline_sha256"],
        "original_sha256": json_io.digest_file(
            root / "checkpoints/precision/selection.json"
        ),
        "scores": scores,
        "ranking": ranking,
        "selected": winner,
        "mel_sha256": _inventory(data / "full"),
    }
    folder = root / _REPORT
    folder.mkdir(exist_ok=True, parents=True)
    lock = folder / "selection.json"
    if lock.exists():
        if _read(folder, lock.name) != result:
            raise ValueError("Frozen finalist selection changed")
    elif any(folder.iterdir()) or (root / _PACKED).exists():
        raise ValueError("Missing original finalist selection")
    else:
        files.write_json(lock, result)
    print(json_io.canonical(result), flush=True)
    return result


def _paths(root: Path, name: str, combined: Path | None) -> tuple[Path, Path]:
    data = root / "datasets"
    if name.startswith("expanded"):
        if combined is None:
            raise ValueError("Missing combined cache")
        data = combined
    return root / "checkpoints/tuning" / name, data


def _publish(
    root: Path, run: Path, data: Path, variant: str, platform: str
) -> None:
    folder = root / _PACKED / variant
    if (folder / "summary.json").exists() and (
        variant != "bf16" or (folder / "evaluations/merge.json").exists()
    ):
        return
    args = (
        "--platform",
        platform,
        "--model",
        root / "models/d1-omni",
        "--output",
        root / _PACKED,
        "--candidate",
        "lora",
        run,
        "--data",
        data / "full",
        "--variant",
        variant,
    )
    if (
        variant == "qat-int4"
        and not (folder / "model").exists()
        and not any(
            (folder / "training/checkpoints").glob("step-*/manifest.json")
        )
    ):
        series.invoke("precision", *args, "--max-steps", "2", "--trace-phases")
    series.invoke("precision", *args, "--test")


def _sources(root: Path, selection: Record, variant: str) -> dict[str, str]:
    name = selection["selected"]
    receipt = _read(root, f"evaluations/tuning/{name}.json")
    if (
        json_io.digest_file(root / f"evaluations/tuning/{name}.json")
        != selection["receipts"][name]
        or json_io.digest_file(
            root / f"checkpoints/tuning/{name}/adapter/config.json"
        )
        != receipt["export"]["adapter_sha256"]
    ):
        raise ValueError("Frozen challenger changed")
    keys = [
        f"{_REPORT}/selection.json",
        f"checkpoints/tuning/{name}/adapter/config.json",
        *baseline_inputs(root),
    ]
    if variant != "native":
        chosen = _read(root, f"{_PACKED}/selection.json")
        entry = chosen["selected"]
        if (
            chosen["candidates"] != [entry]
            or chosen["data_sha256"] != selection["mel_sha256"]
            or entry["mode"] != "lora"
            or entry["checkpoint_sha256"] != receipt["export"]["adapter_sha256"]
            or entry["step"] != receipt["export"]["selected_step"]
            or entry[_F1] != selection["scores"][name][_F1]
        ):
            raise ValueError("Precision run used a different finalist")
        folder = f"{_PACKED}/{variant}"
        manifest = _read(root, f"{folder}/model/manifest.json")
        summary = _read(root, f"{folder}/summary.json")
        if (
            manifest["metadata"]["variant"] != variant
            or manifest["metadata"]["selection_sha256"]
            != json_io.digest_file(root / _PACKED / "selection.json")
            or summary["manifest_sha256"]
            != json_io.digest_file(root / folder / "model/manifest.json")
        ):
            raise ValueError("Precision metadata changed")
        keys.extend(
            [
                f"{_PACKED}/selection.json",
                f"{folder}/summary.json",
                f"{folder}/model/manifest.json",
                f"{folder}/evaluations/test.npz",
            ]
        )
        if variant == "bf16":
            keys.append(f"{folder}/evaluations/merge.json")
    return {k: json_io.digest_file(files.contained_file(root, k)) for k in keys}


def baseline_inputs(root: Path) -> list[str]:
    """Verify B's held-out traces and identify the shared cohort manifests."""
    keys = [
        "teacher-labels/manifest.json",
        "evaluations/comparison/B/metrics.json",
        "evaluations/challenge/B/metrics.json",
    ]
    for cohort in ("independent", "challenge"):
        for part in ("full", "teacher-labels", "onsets", "raw"):
            keys.append(f"datasets/{cohort}/{part}/manifest.json")
    baseline = _read(root, "evaluations/comparison/B/metrics.json")
    _, descriptor, _ = compare_runs.inputs(root, "B")
    compare_runs.verify(
        root,
        baseline,
        {
            "variant": "B",
            "model": "models/d1-omni",
            "descriptor": descriptor.relative_to(root).as_posix(),
            "sha256": json_io.digest_file(descriptor),
        },
    )
    previous = _read(root, "evaluations/challenge/B/metrics.json")
    if json_io.digest_file(
        root / "evaluations/challenge/B/test.npz"
    ) != previous["sha256"]["test.npz"] or any(
        json_io.digest_file(root / f"datasets/challenge/{key}/manifest.json")
        != digest
        for key, digest in previous["inputs"]["manifests"].items()
    ):
        raise ValueError("Original challenge changed")
    return keys


def _measure(
    root: Path,
    selection: Record,
    variant: str,
    combined: Path | None,
    output: Path,
) -> Record:
    """Score one frozen checkpoint in the accelerator child only."""
    model = root / "models/d1-omni"
    run, data = _paths(root, selection["selected"], combined)
    if variant == "native":
        test = output / "test.npz"
        loaded = compare_runs.native(
            root, run, "lora", model, test, cache=data / "features"
        )
    else:
        test = root / _PACKED / variant / "evaluations/test.npz"
        loaded = precision.load_export(root / _PACKED, model, variant)
    return measure(root, loaded, test, output, variant)


def measure(
    root: Path,
    loaded: compare_runs.Loaded,
    test: Path,
    output: Path,
    variant: str = "native",
) -> Record:
    """Use the same decision suite, human cues and B timelines for all runs."""
    model = root / "models/d1-omni"
    result: Record = {
        "replay": replay.trace(test),
        "replay_decoded": replay.trace(test, decoded=root / "teacher-labels"),
        "decisions": decisions.measure(model, loaded[0], loaded[2]),
    }
    if variant != "native":
        summary = _read(root, f"{_PACKED}/{variant}/summary.json")
        if any(
            summary["test"]["agreement/" + key]
            != result["replay"]["agreement"][key]
            for key in ("macro_f1", "accuracy")
        ):
            raise ValueError("Precision test scores changed")
    baseline = _read(root, "evaluations/comparison/B/metrics.json")
    if (
        result["decisions"]["suite_sha256"]
        != baseline["decisions"]["suite_sha256"]
    ):
        raise ValueError("Decision prompts changed")
    deltas = {
        "test": merge_check.compare(root / baseline["paths"]["test"], test)
    }
    for cohort in ("independent", "challenge"):
        folder = root / "datasets" / cohort
        records, digest = train_data.read(
            folder / "full", 32, 8, mode="full", evaluation_only=True
        )
        precision.score(*loaded, records["test"], output, cohort)
        del records
        path = output / f"{cohort}.npz"
        if cohort == "independent":
            if digest != baseline["external_cache_sha256"]:
                raise ValueError("Independent cache changed")
            result[cohort] = independent.measure(path)
            result["independent_decoded"] = independent.measure(
                path, decoded=folder / "teacher-labels"
            )
            reference = root / baseline["paths"]["external"]
        else:
            result[cohort] = challenge.measure(path, folder)
            reference = root / "evaluations/challenge/B/test.npz"
        deltas[cohort] = merge_check.compare(reference, path)
    result["versus_B"] = deltas
    return result


def _score(root: Path, variant: str, combined: Path | None, lock: str) -> None:
    """Publish model-specific traces only after the complete score succeeds."""
    folder = root / _REPORT
    if (
        json_io.digest_file(files.contained_file(folder, "selection.json"))
        != lock
    ):
        raise ValueError("Finalist selection changed before scoring")
    selection = _read(folder, "selection.json")
    training_run.require_devices(1, selection["platform"])
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        stage = Path(scratch) / variant
        stage.mkdir()
        inputs = _sources(root, selection, variant)
        result = _measure(root, selection, variant, combined, stage)
        files.write_json(stage / "metrics.json", result)
        files.write_json(
            stage / "receipt.json",
            {
                "inputs": inputs,
                "files": {
                    p.name: json_io.digest_file(p) for p in stage.iterdir()
                },
            },
        )
        stage.rename(folder / variant)


def _verify(root: Path, selection: Record, variant: str) -> Record:
    folder = root / _REPORT / variant
    receipt = _read(folder, "receipt.json")
    if receipt["inputs"] != _sources(root, selection, variant):
        raise ValueError("Finalist scoring inputs changed")
    traces = {"independent", "challenge"}
    if variant == "native":
        traces.add("test")
    expected = frozenset(
        {f"{key}.{ext}" for key in traces for ext in ("npz", "json")}
        | {"metrics.json"}
    )
    files.verify(
        folder,
        [files.FileEntry(k, v) for k, v in receipt["files"].items()],
        expected_paths=expected,
    )
    if variant != "native":
        model = root / _PACKED / variant / "model"
        hashes = _read(model, "manifest.json")["shards"]
        files.verify(model, [files.FileEntry(k, v) for k, v in hashes.items()])
    return _read(folder, "metrics.json")


def score(
    root: Path, selection: Record, combined: Path | None, *, qat: bool
) -> None:
    """Launch one guarded child at a time, rechecking any completed scores."""
    folder = root / _REPORT
    lock = files.contained_file(folder, "selection.json")
    if _read(folder, lock.name) != selection:
        raise ValueError("Expected the frozen selection")
    digest = json_io.digest_file(lock)
    run, data = _paths(root, selection["selected"], combined)
    for variant in (_VARIANTS if qat else _VARIANTS[:-1]):
        if not (folder / variant).exists():
            if variant != "native":
                _publish(root, run, data, variant, selection["platform"])
            extra = ("--combined", combined) if combined is not None else ()
            series.invoke(
                "finalist",
                "--root",
                root,
                "--child",
                variant,
                "--lock",
                digest,
                *extra,
            )
        result = _verify(root, selection, variant)
        print(
            variant,
            result["replay"]["agreement"]["macro_f1"],
            result["decisions"]["correct"],
            result["challenge"]["groups"]["Pooled"]["student_hits"],
            flush=True,
        )


def main() -> None:
    """Freeze the ordered trial set before any held-out replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--combined", type=Path)
    parser.add_argument("--platform", choices=("tpu", "gpu"), default="tpu")
    parser.add_argument("--revision")
    parser.add_argument("--trial", choices=tuning.TRIALS, action="append")
    parser.add_argument("--qat", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--child", choices=_VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--lock", help=argparse.SUPPRESS)
    args = parser.parse_args()
    limit = float(os.environ.setdefault("TURN_MAX_RSS_GIB", "35"))
    if not math.isfinite(limit) or not 0 < limit <= 35:
        parser.error("Set TURN_MAX_RSS_GIB to a positive value up to 35")
    if args.child:
        if not args.lock or args.trial or args.qat or args.freeze_only:
            parser.error("Expected a single frozen variant")
        _score(args.root, args.child, args.combined, args.lock)
        return
    if not args.trial or args.lock:
        parser.error("Choose at least one completed trial")
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()
    if args.revision is not None and args.revision != head:
        parser.error("Requested revision differs from checkout")
    selection = freeze(
        args.root,
        args.trial,
        head,
        combined=args.combined,
        platform=args.platform,
    )
    if not args.freeze_only:
        score(args.root, selection, args.combined, qat=args.qat)


if __name__ == "__main__":
    main()
