"""Apply sparse human timing only to retained playback windows."""

from collections import Counter
import dataclasses
from pathlib import Path

import numpy as np
import numpy.typing as npt

from examples.turn_detection import extra_corpora
from examples.turn_detection import rough_audio
from examples.turn_detection import train_data
from examples.turn_detection import training_cues
from minifield_training.artifacts import files
from minifield_training.core import json_io

type Labels = dict[str, npt.NDArray[np.int32]]
LABEL_WEIGHT = 6.0
_REPEATS = 6


def align(root: Path, path: Path) -> Labels:
    """Verify the original training membership and align each microphone."""
    raw = root / "raw"
    if json_io.digest_file(raw / "manifest.json") != training_cues.RAW_SHA256:
        raise ValueError("Training source changed")
    manifest = files.read_json(raw, "manifest.json")
    payload = files.read_json(path.parent, path.name)
    pairs = payload.pop("pairs")
    if not pairs or payload != training_cues.binding():
        raise ValueError("Mismatched training cue file")
    labels = {}
    counts: Counter[str] = Counter()
    for stem, tracks in pairs.items():
        session = manifest["sessions"].get(stem)
        if (
            not session
            or session["source"] != "turn"
            or session["split"] != "train"
            or len(tracks) != 2
        ):
            raise ValueError("Expected two retained training tracks")
        for key, track in zip((stem, stem + "--1"), tracks, strict=True):
            name = key + ".npz"
            with np.load(files.contained_file(raw / "train", name)) as data:
                playing = data["playing"]
            if (
                playing.shape != (session["steps"],)
                or playing.dtype != np.bool_
                or playing.sum() != session["playing_steps"][key]
            ):
                raise ValueError("Training playback changed")
            events = [extra_corpora.Event(*row) for row in track["spans"]]
            labels[name], spans = extra_corpora.sparse_labels(events, playing)
            counts.update(e["kind"] for e in spans if e["step"] is not None)
    if not all(any(np.any(v == k) for v in labels.values()) for k in (3, 4)):
        raise ValueError("Expected interruptions and acknowledgements")
    print("ALIGNED", len(pairs), dict(counts), flush=True)
    return labels


def subset(sizes: dict[str, int], labels: Labels, seed: int) -> dict[str, int]:
    """Include matched ordinary pairs and count extra interruption windows."""
    if (
        not labels
        or not labels.keys() <= sizes.keys()
        or any(rough_audio.partner(k) not in labels for k in labels)
    ):
        raise ValueError("Unpaired or missing training cues")
    ordinary = sorted(
        k for k in sizes if k not in labels and not k.endswith("--1.npz")
    )
    np.random.default_rng(seed).shuffle(ordinary)
    selected = set(labels)
    for key in ordinary[: len(labels) // 2]:
        selected.update((key, rough_audio.partner(key)))
    result = {k: sizes[k] for k in sorted(selected)}
    for key, values in labels.items():
        blocks = np.unique(np.flatnonzero(values == 3) // 32)
        result[key] += (_REPEATS - 1) * len(blocks)
    return result


def repeat(rows: list[train_data.Window]) -> list[train_data.Window]:
    """Repeat each positive window once per exposure, excluding context."""
    result = []
    for row in rows:
        result.append(row)
        if np.any(row.labels[row.context :] == 3):
            result.extend(
                dataclasses.replace(row, id=f"{row.id}:repeat-{i}")
                for i in range(1, _REPEATS)
            )
    return result


def recipe(path: Path) -> dict[str, object]:
    """Describe the treatment for the checkpoint identity."""
    return {
        "sha256": json_io.digest_file(path),
        "label_weight": LABEL_WEIGHT,
        "interruption_exposures": _REPEATS,
    }
