"""Compare saved validation predictions on a single shared teacher timeline."""

import argparse
import dataclasses
import hashlib
import io
from pathlib import Path
import re
from typing import Any

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import evaluate
from examples.turn_detection import replay
from examples.turn_detection import train_model
from minifield_training.artifacts import files

type Report = dict[str, Any]
type Codes = NDArray[np.int32]


@dataclasses.dataclass(frozen=True)
class _Trace:
    timeline: str
    spans: dict[str, slice]
    target: Codes
    prediction: Codes
    playing: NDArray[np.bool_]
    metrics: Report


def _load(path: Path) -> _Trace:
    if (
        not re.fullmatch(
            r"(?:validation-[0-9]{8,}|base-validation)\.npz", path.name
        )
        or path.is_symlink()
        or not path.is_file()
    ):
        raise ValueError("Expected a validation trace")
    payload = path.read_bytes()
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        sessions = np.asarray(data["sessions"])
        offsets = np.asarray(data["offsets"])
        playing = np.asarray(data["playing"])
        labels = np.asarray(data["labels"])
        teacher = np.asarray(data["teacher_logits"])
        student = np.asarray(data["student_logits"])
    if (
        sessions.ndim != 1
        or sessions.dtype.kind != "U"
        or not sessions.size
        or len(set(sessions.tolist())) != sessions.size
        or offsets.dtype.kind != "i"
        or offsets.shape != (sessions.size + 1,)
        or offsets[0] != 0
        or offsets[-1] != playing.size
        or np.any(offsets[1:] <= offsets[:-1])
        or playing.ndim != 1
        or playing.dtype != np.bool_
        or labels.shape != playing.shape
        or labels.dtype.kind != "i"
        or teacher.shape != (playing.size, 8)
        or student.shape != teacher.shape
        or teacher.dtype.kind != "f"
        or student.dtype.kind != "f"
        or not np.isfinite(teacher).all()
        or not np.isfinite(student).all()
    ):
        raise ValueError("Invalid validation trace")
    digest = hashlib.sha256()
    for array in (sessions, offsets, playing, labels, teacher):
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    spans = {
        name: slice(offsets[i], offsets[i + 1])
        for i, name in enumerate(sessions.tolist())
    }
    target = teacher.argmax(-1).astype(np.int32)
    prediction = student.argmax(-1).astype(np.int32)
    starts = np.zeros(playing.size, np.bool_)
    starts[offsets[:-1]] = True
    metrics = {
        "path": str(path),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "agreement": evaluate.compare(target, prediction, playing, starts),
        "actions": replay.compare(target, prediction, playing, starts),
    }
    return _Trace(
        digest.hexdigest(), spans, target, prediction, playing, metrics
    )


def _paired(before: _Trace, after: _Trace, span: slice) -> Report:
    teacher = before.target[span]
    left, right = before.prediction[span], after.prediction[span]
    playing = before.playing[span]
    starts = np.zeros(playing.size, np.bool_)
    starts[0] = True
    old = evaluate.compare(teacher, left, playing, starts)
    new = evaluate.compare(teacher, right, playing, starts)
    states = {}
    for code, name in enumerate(train_model.STATES):
        wanted = teacher == code
        added = (right == code) & (left != code)
        removed = (left == code) & (right != code)
        states[name] = {
            "support": int(wanted.sum()),
            "recovered": int((wanted & added).sum()),
            "lost": int((wanted & removed).sum()),
            "added_fp": int((~wanted & added).sum()),
            "removed_fp": int((~wanted & removed).sum()),
            "delta_f1": new[name + "/f1"] - old[name + "/f1"],
        }
    return {
        "steps": len(teacher),
        "delta_accuracy": new["accuracy"] - old["accuracy"],
        "delta_macro_f1": new["macro_f1"] - old["macro_f1"],
        "states": states,
    }


def compare(reference: Path, candidates: list[Path]) -> Report:
    """Measure paired changes relative to a fixed validation checkpoint."""
    if not candidates:
        raise ValueError("Provide at least one candidate")
    base = _load(reference)
    results = []
    for path in candidates:
        candidate = _load(path)
        if candidate.timeline != base.timeline:
            raise ValueError(f"Different validation timeline: {path}")
        delta = {
            group: {
                key: value - base.metrics[group][key]
                for key, value in candidate.metrics[group].items()
            }
            for group in ("agreement", "actions")
        }
        results.append(
            {
                **candidate.metrics,
                "delta": delta,
                "conversations": {
                    name: _paired(base, candidate, span)
                    for name, span in base.spans.items()
                },
            }
        )
    return {
        "target": "teacher_argmax",
        "timeline_sha256": base.timeline,
        "reference": base.metrics,
        "candidates": results,
    }


def main() -> None:
    """Write a paired validation report in the supplied candidate order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--candidate", type=Path, action="append", required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.exists():
        parser.error("Choose a fresh .json report path")
    report = compare(args.reference, args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    files.write_json(args.output, report)


if __name__ == "__main__":
    main()
