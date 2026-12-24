"""Resolve recording aliases before admitting any training perspectives."""

import collections
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from examples.turn_detection import challenge_sample
from examples.turn_detection import corpus
from minifield_training.artifacts import files

type Record = dict[str, Any]


def holdouts(data: Path) -> Record:
    """Index all frozen pairs in a shared hashed ID space."""
    result: Record = {}
    for folder in ("raw", "independent/raw", "challenge/raw"):
        path = files.contained_file(data, folder + "/manifest.json")
        for key, row in json.loads(path.read_bytes())["sessions"].items():
            if folder == "raw":
                if row["split"] == "train":
                    continue
                name = "original-" + challenge_sample.digest(key)[:24]
                people = [challenge_sample.digest(x) for x in row["speakers"]]
            else:
                name = key
                people = row["speakers"]
            if name in result:
                raise ValueError("Repeated held-out recording")
            result[name] = people
    return result


def fingerprint(pcm: corpus.Samples) -> Record:
    """Retain exact stream hashes and one energy value per complete second."""
    mono = np.max(np.abs(pcm), axis=1)
    seconds = mono[: len(mono) // 16000 * 16000].reshape(-1, 16000)
    rms = np.sqrt(np.mean(seconds**2, axis=1))
    return {
        "pcm": [hashlib.sha256(ch.tobytes()).hexdigest() for ch in pcm.T],
        "envelope": np.rint(20 * np.log10(np.maximum(rms, 1e-6)))
        .astype(int)
        .tolist(),
    }


def _links(rows: Record) -> dict[str, list[str]]:
    """Link exact identities first and flag near-identical activity patterns."""
    links: dict[str, list[str]] = collections.defaultdict(list)
    first: dict[str, str] = {}
    lengths: dict[int, list[tuple[str, corpus.Samples]]] = (
        collections.defaultdict(list)
    )
    for name, row in rows.items():
        for key in row["ids"] + row["pcm"]:
            previous = first.setdefault(key, name)
            if previous != name:
                links[previous].append(name)
                links[name].append(previous)
        env = np.asarray(row["envelope"], np.float32)
        if len(env) < 60 or env.std() < 2:
            continue
        env -= env.mean()
        env /= np.linalg.norm(env)
        for size in range(len(env) - 2, len(env) + 3):
            for previous, other in lengths[size]:
                # Small lags also catch a trim or padding in a derived edition.
                if (
                    np.max(np.correlate(env, np.pad(other, 2), mode="valid"))
                    >= 0.90
                ):
                    links[previous].append(name)
                    links[name].append(previous)
        lengths[len(env)].append((name, env))
    return links


def resolve(rows: Record, held: Record) -> tuple[list[str], Record]:
    """Block entire connected components, then use one source per recording."""
    if any(
        key not in rows or rows[key]["speakers"] != people
        for key, people in held.items()
    ):
        raise ValueError("Missing or changed held-out recording")
    pairs = {tuple(sorted(pair)) for pair in held.values()}
    people = {p for pair in pairs for p in pair}
    links = _links(rows)
    seen: set[str] = set()
    selected = []
    exclusions = {}
    for name in rows:
        if name in seen:
            continue
        group: set[str] = set()
        pending = [name]
        while pending:
            key = pending.pop()
            if key not in group:
                group.add(key)
                pending.extend(links[key])
        seen.update(group)
        blocked = any(
            tuple(sorted(rows[key]["speakers"])) in pairs for key in group
        )
        if not blocked:
            selected.append(name)
        for key in sorted(group):
            if blocked or key != name:
                exclusions[key] = "held_pair_or_alias" if blocked else name
    actors = collections.Counter(
        p for key in selected for p in rows[key]["speakers"]
    )
    return selected, {
        "excluded_recordings": exclusions,
        "held_out_recordings": len(held),
        "training_speakers": len(actors),
        "shared_speakers": len(people.intersection(actors)),
        "shared_speaker_streams": sum(actors[p] for p in people),
        "training_pairs": len(
            {tuple(sorted(rows[k]["speakers"])) for k in selected}
        ),
    }
