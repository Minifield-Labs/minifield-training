"""Blind listening packets and paired held-out turn comparisons."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import wave

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import evaluate
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.core import json_io

_INTERVAL = 5120
_STEPS = 16
_CONTEXT = 8
_HEADER = ["clip", "start_ms", "playing", "score", "state"]
_SOURCES = ("human", "machine", "synthetic")


def _audio(path: Path, steps: int) -> NDArray[np.float32]:
    """Read the original mono samples without using any supervision."""
    with np.load(path, allow_pickle=False) as archive:
        pcm: NDArray[np.float32] = archive["pcm"]
    if (
        pcm.shape != (_INTERVAL * steps + 240,)
        or pcm.dtype != np.float32
        or not np.isfinite(pcm).all()
    ):
        raise ValueError("Invalid microphone timeline")
    return pcm


def _write_clip(
    path: Path, channels: list[NDArray[np.float32]], left: int, right: int
) -> None:
    """Keep the microphone first and the other speaker second if available."""
    samples = np.stack(
        [ch[left * _INTERVAL : right * _INTERVAL + 240] for ch in channels],
        axis=1,
    )
    with wave.open(str(path), "wb") as output:
        output.setnchannels(len(channels))
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(
            np.rint(samples.clip(-1, 1) * 32767).astype("<i2").tobytes()
        )


def packet(
    raw: Path, directory: Path, *, windows: int = 8, seed: int = 43
) -> None:
    """Sample nonoverlapping target windows without seeing either model."""
    if windows < 1:
        raise ValueError("Choose at least one window per session")
    manifest = files.contained_file(raw, "manifest.json")
    records = json.loads(manifest.read_text(encoding="utf-8"))["sessions"]
    expected = {
        name: entry["steps"]
        for entry in records.values()
        if entry["split"] == "test"
        for name in entry["playing_steps"]
    }
    paths = sorted((raw / "test").glob("*.npz"))
    if not expected or {path.stem for path in paths} != set(expected):
        raise ValueError("Held-out session inventory mismatch")
    directory.mkdir(parents=True)
    review = directory / "review"
    review.mkdir()
    rng = random.Random(seed)
    offsets = [0]
    flags = hashlib.sha256()
    rows: list[list[str]] = []
    positions: list[int] = []
    clip = 0
    checksums = {}
    for path in paths:
        name = path.stem
        steps = expected[name]
        source = files.contained_file(raw, f"test/{path.name}")
        with np.load(source, allow_pickle=False) as archive:
            playing = np.asarray(archive["playing"])
        if steps < 1 or playing.shape != (steps,) or playing.dtype != np.bool_:
            raise ValueError("Invalid playback timeline")
        flags.update(playing.tobytes())
        channels = [_audio(source, steps)]
        pair = (
            name.removesuffix("--1") if name.endswith("--1") else name + "--1"
        )
        if pair in expected:
            channels.append(
                _audio(files.contained_file(raw, f"test/{pair}.npz"), steps)
            )
        choices = range(0, steps, _STEPS)
        for start in rng.sample(choices, min(windows, len(choices))):
            clip += 1
            filename = f"clip-{clip:04d}.wav"
            left = max(0, start - _CONTEXT)
            right = min(steps, start + _STEPS + _CONTEXT)
            _write_clip(review / filename, channels, left, right)
            checksums[filename] = json_io.digest_file(review / filename)
            for index in range(left, right):
                target = start <= index < start + _STEPS
                rows.append(
                    [
                        filename,
                        str((index - left) * 320),
                        str(int(playing[index])),
                        str(int(target)),
                    ]
                )
                positions.append(offsets[-1] + index if target else -1)
        offsets.append(offsets[-1] + steps)
    with (review / "labels.csv").open(
        "x", newline="", encoding="utf-8"
    ) as table:
        writer = csv.writer(table)
        writer.writerow(_HEADER)
        writer.writerows([*row, ""] for row in rows)
    info = {
        "sessions": [path.stem for path in paths],
        "offsets": offsets,
        "playing_sha256": flags.hexdigest(),
        "manifest_sha256": json_io.digest_file(manifest),
        "clips": checksums,
        "seed": seed,
        "windows": windows,
        "rows": rows,
        "positions": positions,
    }
    files.write_json(directory / "index.json", info)


def _labels(
    path: Path, rows: list[list[str]], positions: list[int], size: int
) -> NDArray[np.int32]:
    labels = np.full(size, -1, dtype=np.int32)
    seen: set[int] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != _HEADER:
            raise ValueError("Unexpected annotation columns")
        for row, expected, index in zip(reader, rows, positions, strict=True):
            if row[:-1] != expected:
                raise ValueError("Annotation timeline changed")
            state = row[-1].strip()
            if index == -1:
                if state:
                    raise ValueError("Unexpected label on a context interval")
                continue
            if index in seen or not 0 <= index < size:
                raise ValueError("Duplicate or invalid interval")
            seen.add(index)
            if state:
                labels[index] = train_model.STATES.index(state)
    return labels


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _results(
    labels: NDArray[np.int32],
    logits: NDArray[np.float32],
    playing: NDArray[np.bool_],
    starts: NDArray[np.bool_],
) -> dict[str, object]:
    if logits.shape != (labels.size, 8) or not np.isfinite(logits).all():
        raise ValueError("Invalid held-out logits")
    metrics = evaluate.compare(
        labels, logits.argmax(-1).astype(np.int32), playing, starts
    )
    if not metrics:
        return {}
    matched = metrics["take_turn/matched"]
    extra = metrics["take_turn/extra"]
    missed = metrics["take_turn/missed"]
    return {
        "raw": metrics,
        "missed_interrupt_rate": _ratio(missed, missed + matched),
        "false_interrupt_share": _ratio(extra, extra + matched),
        "ack_as_interrupt_rate": _ratio(
            metrics["ack_as_interrupt"], int(np.sum((labels == 4) & playing))
        ),
        "premature_end_rate": _ratio(
            metrics["premature_end_steps"],
            int(np.isin(labels, [1, 3, 5, 6]).sum()),
        ),
        "resumption_recall": _ratio(
            metrics["resumed/matched"],
            metrics["resumed/matched"] + metrics["resumed/missed"],
        ),
    }


def score(
    directory: Path, trace: Path, *, reviewer: str, source: str
) -> dict[str, object]:
    """Apply the same independently supplied labels to both logit streams."""
    if not reviewer.strip() or source not in _SOURCES:
        raise ValueError("Declare the reviewer and annotation source")
    index = files.contained_file(directory, "index.json")
    info = json.loads(index.read_text(encoding="utf-8"))
    table = files.contained_file(directory, "review/labels.csv")
    files.verify(
        table.parent, (files.FileEntry(k, v) for k, v in info["clips"].items())
    )
    with np.load(trace, allow_pickle=False) as archive:
        playing = np.asarray(archive["playing"])
        if (
            archive["sessions"].tolist() != info["sessions"]
            or archive["offsets"].tolist() != info["offsets"]
            or playing.shape != (info["offsets"][-1],)
            or playing.dtype != np.bool_
            or hashlib.sha256(playing.tobytes()).hexdigest()
            != info["playing_sha256"]
        ):
            raise ValueError("Held-out trace does not match review timeline")
        labels = _labels(table, info["rows"], info["positions"], playing.size)
        starts = np.zeros(playing.size, dtype=np.bool_)
        starts[info["offsets"][:-1]] = True
        results = {
            role: _results(labels, archive[f"{role}_logits"], playing, starts)
            for role in ("teacher", "student")
        }
    return {
        "reviewer": reviewer,
        "declared_source": source,
        "trace_sha256": json_io.digest_file(trace),
        "index_sha256": json_io.digest_file(index),
        "labels_sha256": json_io.digest_file(table),
        "held_out_steps": labels.size,
        "held_out_sessions": len(info["sessions"]),
        "reviewed_sessions": sum(
            bool((labels[left:right] >= 0).any())
            for left, right in zip(
                info["offsets"][:-1], info["offsets"][1:], strict=True
            )
        ),
        "requested_steps": sum(i >= 0 for i in info["positions"]),
        "labelled_steps": int((labels >= 0).sum()),
        "missing_states": [
            name
            for i, name in enumerate(train_model.STATES)
            if not (labels == i).any()
        ],
        **results,
    }


def main() -> None:
    """Build a private review packet or score its completed CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    build = stages.add_parser("packet")
    build.add_argument("--raw", type=Path, required=True)
    build.add_argument("--directory", type=Path, required=True)
    build.add_argument("--windows", type=int, default=8)
    build.add_argument("--seed", type=int, default=43)
    report = stages.add_parser("score")
    report.add_argument("--directory", type=Path, required=True)
    report.add_argument("--trace", type=Path, required=True)
    report.add_argument("--reviewer", required=True)
    report.add_argument("--source", required=True, choices=_SOURCES)
    args = parser.parse_args()
    if args.stage == "packet":
        packet(args.raw, args.directory, windows=args.windows, seed=args.seed)
    else:
        print(
            json_io.canonical(
                score(
                    args.directory,
                    args.trace,
                    reviewer=args.reviewer,
                    source=args.source,
                )
            )
        )


if __name__ == "__main__":
    main()
