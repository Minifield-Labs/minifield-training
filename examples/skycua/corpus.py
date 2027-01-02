"""Admit SkyCUA records after reserving all validation observations."""

import argparse
import collections
from collections.abc import Mapping
import dataclasses
import json
from pathlib import Path

from examples.skycua import records
from minifield_training.artifacts import files
from minifield_training.core import json_io

_EXPECTED = {
    "validation": {
        "grounding": 1_045,
        "action": 3_001,
        "handoff": 3_001,
        "collaboration": 3_201,
    },
    "train": {
        "grounding": 88_955,
        "action": 96_000,
        "handoff": 28_712,
        "collaboration": 9_600,
    },
}


@dataclasses.dataclass(frozen=True)
class Corpus:
    """Ordered examples with published validation membership preserved."""

    train: dict[str, list[records.Record]]
    validation: dict[str, list[records.Record]]


def _episode(row: Mapping[str, object]) -> tuple[str, str] | None:
    source = row.get("source")
    if not isinstance(source, str) or not source.strip():
        return None
    for field in ("episode_id", "trajectory_id", "trajectory"):
        value = row.get(field)
        if isinstance(value, bool) or not isinstance(value, str | int):
            continue
        name = str(value).strip()
        if name.lower() not in ("", "-1", "none", "null", "unknown", "n/a"):
            return source, name
    return None


@dataclasses.dataclass
class _Holdout:
    """Validation identities reserved across all stages."""

    images: set[str] = dataclasses.field(default_factory=set)
    episodes: set[tuple[str, str]] = dataclasses.field(default_factory=set)

    def reserve(self, image: str, episode: tuple[str, str] | None) -> None:
        """Remember a validation example regardless of its stage."""
        self.images.add(image)
        if episode is not None:
            self.episodes.add(episode)

    def overlap(self, image: str, episode: tuple[str, str] | None) -> str:
        """Return one exclusion reason even when both identities match."""
        same_episode = episode is not None and episode in self.episodes
        if image in self.images:
            return "both" if same_episode else "image"
        return "episode" if same_episode else ""


def _parse(stage: str, line: bytes) -> tuple[records.Record, dict[str, object]]:
    try:
        row = json_io.object_map(json.loads(line))
    except (ValueError, RecursionError):
        raise ValueError("Invalid JSON object") from None
    return records.parse(stage, row), row


def _load(
    root: Path, stage: str, split: str, held: _Holdout
) -> list[records.Record]:
    name = f"{stage}/{split}.jsonl"
    examples: list[records.Record] = []
    images: set[str] = set()
    actions: collections.Counter[str] = collections.Counter()
    counts: collections.Counter[str] = collections.Counter()
    errors: collections.Counter[str] = collections.Counter()
    first_bad: dict[str, int] = {}
    excluded = {"image": 0, "episode": 0, "both": 0}
    bad_refs = 0
    total = 0
    with files.contained_file(root, name).open("rb") as stream:
        for total, line in enumerate(stream, 1):
            try:
                item, row = _parse(stage, line)
            except ValueError as error:
                bad_refs += isinstance(error, records.InvalidFrame)
                reason = str(error)
                errors[reason] += 1
                first_bad.setdefault(reason, total)
                continue
            episode = _episode(row)
            if split == "validation":
                held.reserve(item.image, episode)
            elif overlap := held.overlap(item.image, episode):
                excluded[overlap] += 1
                continue
            examples.append(item)
            images.add(item.image)
            kind = records.ACTIONS[item.action]
            actions[kind] += 1
            counts["plans"] += item.has_plan
            counts["point"] += item.point is not None
            counts["box"] += item.box is not None
            counts["drag_end"] += item.end is not None
            counts["handoff"] += item.handoff == 1
            counts["missing_payload"] += (
                item.action in records.COPY_ACTIONS and item.text is None
            )
            counts["present"] += row["grounding"] is True and kind == "click"
            counts["absent"] += kind == "absent"
    summary = {
        "file": name,
        "rows": total,
        "kept": len(examples),
        "unique_images": len(images),
        "excluded": excluded,
        "invalid": errors.total(),
        "bad_refs": bad_refs,
        "reasons": errors,
        "first_bad_line": first_bad,
        "actions": actions,
        **counts,
    }
    print("CORPUS", json_io.canonical(summary), flush=True)
    if errors:
        reason = next(iter(errors))
        raise ValueError(f"{name}:{first_bad[reason]} {reason}")
    expected = _EXPECTED[split][stage]
    if total != expected:
        raise ValueError(f"{name} expected {expected} rows, got {total}")
    return examples


def grounding_validation(root: Path) -> list[records.Record]:
    """Read the published grounding split without loading training data."""
    return _load(root, "grounding", "validation", _Holdout())


def read(root: Path) -> Corpus:
    """Read each label file once and print its aggregate admission report."""
    held = _Holdout()
    validation = {
        stage: _load(root, stage, "validation", held)
        for stage in records.STAGES
    }
    train = {
        stage: _load(root, stage, "train", held) for stage in records.STAGES
    }
    print(
        "UNIQUE_IMAGES",
        "validation",
        len(held.images),
        "train",
        len({item.image for rows in train.values() for item in rows}),
        flush=True,
    )
    return Corpus(train, validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    read(parser.parse_args().root)
