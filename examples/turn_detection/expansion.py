"""Sample additional training pairs from the pinned processed corpus."""

import argparse
import collections
import dataclasses
import hashlib
import importlib
import json
from pathlib import Path
import re
import tempfile
from typing import Any

import numpy as np

from examples.turn_detection import challenge_sample
from examples.turn_detection import extra_corpora
from minifield_training.artifacts import files
from minifield_training.core import json_io

type Record = dict[str, Any]
_SOURCE = "processed"
_REPO = extra_corpora.SOURCES[_SOURCE]
_PER_SHARD = 4
_PROBE = "independent/probe.json"
_ORIGINAL = "raw/manifest.json"
_HOLDOUT = "independent/raw/manifest.json"
_CHALLENGE = "challenge/raw/manifest.json"


@dataclasses.dataclass
class _Exclusions:
    """Compare all recordings and speakers in a single hash namespace."""

    sessions: set[str] = dataclasses.field(default_factory=set)
    speakers: set[str] = dataclasses.field(default_factory=set)

    def add(self, index: Record, *, hashed: bool) -> None:
        """Validate the source inventory before using it for exclusion."""
        rows = json_io.object_map(index["sessions"])
        splits: collections.Counter[str] = collections.Counter()
        sources: collections.Counter[str] = collections.Counter()
        for name, value in rows.items():
            row: Record = json_io.object_map(value)
            pair = row["speakers"]
            if (
                not name
                or name.strip() != name
                or not isinstance(pair, list)
                or len(pair) != 2
                or any(
                    not isinstance(x, str) or not x or x.strip() != x
                    for x in pair
                )
                or pair[0] == pair[1]
            ):
                raise ValueError("Missing or malformed recording or speaker ID")
            splits[str(row["split"])] += 1
            if hashed:
                key = row["session_hash"]
                source = row["source"]
                if (
                    not all(
                        re.fullmatch("[0-9a-f]{64}", x) for x in [key, *pair]
                    )
                    or source not in extra_corpora.SOURCES
                    or name != source + "-" + key[:24]
                ):
                    raise ValueError("Invalid held-out identifier")
                sources[source] += 1
                self.sessions.add(key)
                self.speakers.update(pair)
            else:
                self.sessions.add(challenge_sample.digest(name))
                self.speakers.update(map(challenge_sample.digest, pair))
        required = {"test"} if hashed else {"train", "validation", "test"}
        if set(splits) != required or dict(splits) != index["split_counts"]:
            raise ValueError("Incomplete exclusion inventory")
        if hashed and (
            index["evaluation_only"] is not True
            or dict(sources) != index["source_counts"]
        ):
            raise ValueError("Incomplete evaluation sources")


def exclusion_inputs(data: Path) -> tuple[Record, Record, _Exclusions]:
    """Verify the original split and both external evaluation cohorts."""
    paths = {
        key: files.contained_file(data, key)
        for key in (_PROBE, _ORIGINAL, _HOLDOUT, _CHALLENGE)
    }
    hashes = {key: json_io.digest_file(p) for key, p in paths.items()}
    probe = json.loads(paths[_PROBE].read_bytes())[_SOURCE]
    items = probe["items"]
    if (
        probe["repo"] != _REPO
        or not re.fullmatch("[0-9a-f]{40}", probe["revision"])
        or items != extra_corpora.inventory(_SOURCE, items)
        or len(items) != len(set(items))
    ):
        raise ValueError("Invalid processed corpus pin")
    blocked = _Exclusions()
    blocked.add(json.loads(paths[_ORIGINAL].read_bytes()), hashed=False)
    for key in (_HOLDOUT, _CHALLENGE):
        holdout = json.loads(paths[key].read_bytes())
        if (
            holdout["probe_sha256"] != hashes[_PROBE]
            or holdout["excluded_sha256"] != hashes[_ORIGINAL]
        ):
            raise ValueError("Exclusions differ from the sampled sources")
        if key == _HOLDOUT:
            if holdout["revisions"][_SOURCE] != probe["revision"] or set(
                holdout["source_counts"]
            ) != set(extra_corpora.SOURCES):
                raise ValueError("Missing or changed independent source")
        elif holdout["challenge"]["identity"]["raw_sha256"] != hashes[
            _HOLDOUT
        ] or set(holdout["source_counts"]) != {"turn"}:
            raise ValueError("Challenge exclusions differ")
        blocked.add(holdout, hashed=True)
    return probe, hashes, blocked


def _pcm_digest(path: Path) -> str:
    with np.load(path, allow_pickle=False) as archive:
        wave = archive["pcm"]
        if wave.ndim != 1 or wave.dtype != np.float32 or not wave.size:
            raise ValueError("Expected mono float32 speech")
        return hashlib.sha256(memoryview(wave).cast("B")).hexdigest()


def _check_audio(data: Path, stage: Path, candidates: Record) -> int:
    """Block exact resampled streams even across different ID namespaces."""
    selected = {
        _pcm_digest(files.contained_file(stage, key)) for key in candidates
    }
    count = 0
    for key in (_ORIGINAL, _HOLDOUT, _CHALLENGE):
        path = files.contained_file(data, key)
        rows = json.loads(path.read_bytes())["sessions"]
        for row in rows.values():
            if row["split"] == "train":
                continue
            if not row["playing_steps"]:
                raise ValueError("Expected held-out microphone streams")
            for stem in row["playing_steps"]:
                name = row["split"] + "/" + stem + ".npz"
                if (
                    _pcm_digest(files.contained_file(path.parent, name))
                    in selected
                ):
                    raise ValueError("Expansion duplicates held-out PCM")
                count += 1
    return count


def _collect(
    api: Any,
    soundfile: Any,
    directory: Path,
    probe: Record,
    blocked: _Exclusions,
    count: int,
    seed: int,
) -> Record:
    directory.mkdir(parents=True)
    selection = extra_corpora.Sample(
        directory,
        set(),
        set(),
        set(),
        seed,
        None,
        split="train",
        blocked_sessions=blocked.sessions,
        blocked_speakers=blocked.speakers,
    )
    items = sorted(probe["items"], key=selection.order)
    for item in items:
        remaining = count - len(selection.sessions)
        if not remaining:
            break
        with tempfile.TemporaryDirectory() as scratch:
            hub = extra_corpora.Hub(
                api, _SOURCE, probe["revision"], Path(scratch)
            )
            quota = min(_PER_SHARD, remaining)
            extra_corpora.sample_shard(hub, soundfile, item, selection, quota)
    if len(selection.sessions) != count:
        raise ValueError("Insufficient eligible processed pairs")
    return {
        "sessions": selection.sessions,
        "unique_speakers": len(selection.seen),
        "skipped": dict(selection.skipped),
        "steps": 2 * sum(row["steps"] for row in selection.sessions.values()),
        "raw_files": {
            "train/" + p.name: json_io.digest_file(p)
            for p in sorted(directory.glob("*.npz"))
        },
    }


def _verify(
    directory: Path, expected: Record, blocked: _Exclusions, probe: Record
) -> Record:
    manifest = files.read_json(directory, "manifest.json")
    rows = manifest["sessions"]
    if (
        any(manifest[k] != v for k, v in expected.items())
        or len(rows) != expected["split_counts"]["train"]
        or manifest["heldout_pcm_checked"] < 1
    ):
        raise ValueError("Expansion inputs changed")
    keys: set[str] = set()
    people: set[str] = set()
    pairs = set()
    shards: collections.Counter[str] = collections.Counter()
    for name, row in rows.items():
        stems = {name, name + "--1"}
        pair = tuple(sorted(row["speakers"]))
        shards[row["item"]] += 1
        if (
            row["source"] != _SOURCE
            or row["item"] not in probe["items"]
            or shards[row["item"]] > _PER_SHARD
            or name != _SOURCE + "-" + row["session_hash"][:24]
            or not re.fullmatch("[0-9a-f]{64}", row["session_hash"])
            or len(pair) != 2
            or len(set(pair)) != 2
            or any(not re.fullmatch("[0-9a-f]{64}", p) for p in pair)
            or pair in pairs
            or row["steps"] < 1
            or row["split"] != "train"
            or set(row["playing_steps"]) != stems
            or row["session_hash"] in blocked.sessions
            or blocked.speakers.intersection(row["speakers"])
        ):
            raise ValueError("Invalid expansion membership")
        pairs.add(pair)
        people.update(pair)
        keys.update("train/" + stem + ".npz" for stem in stems)
    if (
        len(people) != manifest["unique_speakers"]
        or 2 * sum(r["steps"] for r in rows.values()) != manifest["steps"]
    ):
        raise ValueError("Expansion totals changed")
    actual = {
        p.relative_to(directory).as_posix() for p in directory.glob("*/*.npz")
    }
    if actual != keys:
        raise ValueError("Unexpected expansion files")
    files.verify(
        directory,
        (files.FileEntry(k, v) for k, v in manifest["raw_files"].items()),
        expected_paths=frozenset(keys),
    )
    return dict(manifest)


def _metadata(
    data: Path, count: int, seed: int
) -> tuple[Record, Record, _Exclusions]:
    if count < 1:
        raise ValueError("Expected a positive pair count")
    probe, hashes, blocked = exclusion_inputs(data)
    metadata = {
        "format": "minifield.turn-expansion/2",
        "training_only": True,
        "evaluation_only": False,
        "reverse": True,
        "seed": seed,
        "max_pairs_per_shard": _PER_SHARD,
        "repo": _REPO,
        "revisions": {_SOURCE: probe["revision"]},
        "attribution": "otoearth, CC BY 4.0, resampled with playback flags",
        "input_sha256": hashes,
        "excluded_sessions": len(blocked.sessions),
        "excluded_speakers": len(blocked.speakers),
        "source_counts": {_SOURCE: count},
        "split_counts": {"train": count},
    }
    return metadata, probe, blocked


def scratch_paths(root: Path, output: Path) -> tuple[Path, Path]:
    """Reject overlap between resolved source and scratch trees."""
    source, scratch = root.resolve(), output.resolve()
    if (
        output.is_symlink()
        or scratch.is_relative_to(source)
        or source.is_relative_to(scratch)
    ):
        raise ValueError("Use separate experiment and scratch directories")
    return source, scratch


def verify(root: Path) -> Record:
    """Recheck a published sample against all original and held-out IDs."""
    data = root / "datasets"
    dest = data / "expansion/raw"
    index = files.read_json(dest, "manifest.json")
    metadata, probe, blocked = _metadata(
        data, index["split_counts"]["train"], index["seed"]
    )
    return _verify(dest, metadata, blocked, probe)


def sample(
    api: Any, soundfile: Any, root: Path, *, count: int = 24, seed: int = 61
) -> Record:
    """Publish both perspectives in training only after verifying membership."""
    data = root / "datasets"
    metadata, probe, blocked = _metadata(data, count, seed)
    dest = data / "expansion/raw"
    if dest.exists():
        return _verify(dest, metadata, blocked, probe)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with files.staged_directory(dest) as stage:
        result = _collect(
            api, soundfile, stage / "train", probe, blocked, count, seed
        )
        result["heldout_pcm_checked"] = _check_audio(
            data, stage, result["raw_files"]
        )
        files.write_json(stage / "manifest.json", {**metadata, **result})
        manifest = _verify(stage, metadata, blocked, probe)
    return manifest


def main() -> None:
    """Use only the Colab data environment and a read token on stdin."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=61)
    args = parser.parse_args()
    api = extra_corpora.colab_client(parser)
    summary = sample(
        api,
        importlib.import_module("soundfile"),
        args.root,
        count=args.count,
        seed=args.seed,
    )
    print(
        json_io.canonical(
            {
                k: v
                for k, v in summary.items()
                if k not in ("raw_files", "sessions")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
