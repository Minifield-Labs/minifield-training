"""Build a private training pool from pinned full-duplex corpora on Colab."""

import argparse
from collections import Counter
from collections.abc import Iterator
import importlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import numpy as np

from examples.turn_detection import challenge_sample
from examples.turn_detection import corpus
from examples.turn_detection import expansion
from examples.turn_detection import extra_corpora
from examples.turn_detection import recording_pool
from minifield_training.artifacts import files
from minifield_training.core import json_io

_ORIGINAL = "otoearth/otoSpeech-full-duplex-task-oriented-20h"
_PIN = "1a575fae19e8d6c4ccbe1a3a315fcaa11c352ce0"
_ORDER = ("original", "processed", "v2", "turn")
type Record = dict[str, Any]
type Recording = tuple[str, str, corpus.Speakers, corpus.Samples, int]


def plan(api: Any, data: Path, sources: str) -> Record:
    """Reuse the registered evaluation identities and freeze original shards."""
    info = api.dataset_info(repo_id=_ORIGINAL, revision=_PIN)
    original = sorted(
        s.rfilename
        for s in info.siblings
        if s.rfilename.startswith("data/train/shard-")
        and s.rfilename.endswith(".tar")
    )
    if info.sha != _PIN:
        raise ValueError("Changed original revision")
    return _identity(data, sources, original)


def _identity(data: Path, sources: str, original: list[str]) -> Record:
    _, hashes, _ = expansion.exclusion_inputs(data)
    probes = extra_corpora.pinned_reports(data / "independent/probe.json")
    if len(set(original)) != 13 or original != sorted(set(original)):
        raise ValueError("Unexpected original corpus inventory")
    selected = _ORDER if sources == "all" else _ORDER[:-1]
    inventory = {"original": original}
    for name in selected[1:]:
        items = probes[name]["items"]
        if len(items) != {"processed": 61, "v2": 11, "turn": 420}[name] or len(
            items
        ) != len(set(items)):
            raise ValueError("Incomplete source inventory")
        inventory[name] = sorted(items)
    return {
        "format": "minifield.all-corpora/1",
        "exclusions": hashes,
        "items": inventory,
        "revisions": {
            "original": _PIN,
            **{s: extra_corpora.REVISIONS[s] for s in selected[1:]},
        },
        "repositories": {
            "original": _ORIGINAL,
            **{s: extra_corpora.SOURCES[s] for s in selected[1:]},
        },
        "attribution": (
            "otoearth, CC BY 4.0 for original/processed/v2, "
            "oto Speech License v1.0 for turn. Resampled, split channels "
            "and derived partner playback."
        ),
        "private_research": True,
    }


def _read(
    hub: extra_corpora.Hub, library: Any, items: list[str]
) -> Iterator[Recording]:
    if hub.source == "turn":
        for task in items:
            pair = extra_corpora.turn_actors(hub, task)
            wave, rate = extra_corpora.stereo_recording(library, hub, task)
            yield task, task, pair, wave, rate
        return
    shard = hub.get(items[0])
    metadata = {}
    for key, payload in corpus.members([shard], ".json"):
        sid = json.loads(payload).get(
            "session_id", key if hub.source == "original" else None
        )
        if (
            not isinstance(sid, str | int)
            or isinstance(sid, bool)
            or not str(sid).strip()
        ):
            raise ValueError("Invalid source session ID")
        metadata[key] = (str(sid).strip(), corpus.speaker_ids(payload))
    if not metadata:
        raise ValueError("Empty archive")
    for key, audio in corpus.members([shard], ".flac"):
        alias, actors = metadata.pop(key)
        pcm, rate = extra_corpora.stereo_recording(library, hub, key, audio)
        yield key, alias, actors, pcm, rate
    if metadata:
        raise ValueError("Missing audio for archive members")


def _batch(
    api: Any, library: Any, dest: Path, request: Record, held: Record
) -> Record:
    if dest.exists():
        receipt = json.loads(
            files.contained_file(dest, "batch.json").read_bytes()
        )
        if receipt["request"] != request:
            raise ValueError("Batch identity changed")
        return dict(receipt["sessions"])
    source = request["source"]
    rows: Record = {}
    pairs = {tuple(sorted(p)) for p in held.values()}
    with (
        tempfile.TemporaryDirectory() as temp,
        tempfile.TemporaryDirectory(dir=dest.parent) as stage,
    ):
        pending = Path(stage) / "complete"
        pending.mkdir()
        local = Path(temp) / "converted"
        hub = extra_corpora.Hub(
            api, source, request["revision"], Path(temp), request["repo"]
        )
        for key, alias, actors, wave, rate in _read(
            hub, library, request["items"]
        ):
            digest = challenge_sample.digest(key)
            name = source + "-" + digest[:24]
            if name in rows:
                raise ValueError("Duplicate recording ID")
            pcm = corpus.resample(wave, rate)
            people = [challenge_sample.digest(p) for p in actors]
            row = {
                "session_hash": digest,
                "ids": sorted(
                    {
                        challenge_sample.digest(value)
                        for s in (key, alias)
                        for value in (s, s.lower())
                    }
                ),
                "speakers": people,
                "source": source,
                "batch": dest.name,
                "steps": (len(pcm) - 240) // 5120,
                "source_rate": rate,
                **recording_pool.fingerprint(pcm),
            }
            if tuple(sorted(people)) not in pairs:
                counts = corpus.write_channels(name, pcm, local, True)
                row["playing_steps"] = counts
                row["hashes"] = {}
                for stem in counts:
                    path = local / f"{stem}.npz"
                    row["hashes"][stem] = json_io.digest_file(path)
                    shutil.copyfile(path, pending / path.name)
                    path.unlink()
            rows[name] = row
        files.write_json(
            pending / "batch.json", {"request": request, "sessions": rows}
        )
        pending.rename(dest)
    return rows


def _turn_exclusions(data: Path) -> Record:
    """Include cached turn holdout fingerprints in the CC-only audit."""
    rows: Record = {}
    for folder in ("independent", "challenge"):
        base = data / folder
        index = json.loads(
            files.contained_file(base, "raw/manifest.json").read_bytes()
        )
        manifest = json.loads(
            files.contained_file(base, "onsets/manifest.json").read_bytes()
        )
        for key, row in index["sessions"].items():
            if row["source"] != "turn":
                continue
            channels = []
            for name in (key, key + "--1"):
                path = files.contained_file(base, f"raw/test/{name}.npz")
                if json_io.digest_file(path) != manifest["raw_files"][name]:
                    raise ValueError("Changed turn holdout")
                with np.load(path, allow_pickle=False) as stream:
                    channels.append(stream["pcm"])
            rows[key] = {
                "ids": [row["session_hash"]],
                "speakers": row["speakers"],
                **recording_pool.fingerprint(np.stack(channels, axis=1)),
            }
    return rows


def _publish(
    directory: Path, rows: Record, held: Record, identity: Record
) -> Record:
    kept, audit = recording_pool.resolve(rows, held)
    if not kept:
        raise ValueError("No eligible training records")
    raw = directory / "raw"
    (raw / "train").mkdir(parents=True, exist_ok=True)
    hashes = {}
    sessions = {}
    for name in kept:
        row = rows[name]
        batch = directory / "staging" / row["batch"]
        sessions[name] = {
            k: v for k, v in row.items() if k not in ("hashes", "envelope")
        }
        sessions[name]["split"] = "train"
        for stem in (name, name + "--1"):
            key = f"train/{stem}.npz"
            hashes[key] = row["hashes"][stem]
            target = raw / key
            if not target.exists():
                files.contained_file(batch, stem + ".npz").rename(target)
    manifest = {
        **identity,
        **audit,
        "training_only": True,
        "evaluation_only": False,
        "reverse": True,
        "split_counts": {"train": len(kept)},
        "source_counts": dict(Counter(rows[k]["source"] for k in kept)),
        "steps": 2 * sum(rows[k]["steps"] for k in kept),
        "sessions": sessions,
        "raw_files": hashes,
    }
    verify(raw, manifest)
    files.write_json(raw / "manifest.json", manifest)
    return manifest


def blocked(sessions: Record, held: Record) -> set[str]:
    """Check retained aliases and either speaker order across all sources."""
    ids = {key.rsplit("-", 1)[-1] for key in held}
    pairs = {tuple(sorted(pair)) for pair in held.values()}
    rejected = set()
    for name, row in sessions.items():
        if (
            name in held
            or row["session_hash"][:24] in ids
            or any(alias[:24] in ids for alias in row["ids"])
            or tuple(sorted(row["speakers"])) in pairs
        ):
            rejected.add(name)
    return rejected


def _check_holdouts(sessions: Record, held: Record) -> None:
    if blocked(sessions, held):
        raise ValueError("Training pool contains a held-out ID or pair")


def checked_plan(data: Path) -> Record:
    """Verify frozen source pins and exclusions without a network request."""
    lock: Record = json.loads(
        files.contained_file(data, "all/plan.json").read_bytes()
    )
    if lock != _identity(data, "all", lock["items"]["original"]):
        raise ValueError("Changed full training plan")
    return lock


def verify(
    raw: Path,
    manifest: Record,
    *,
    verify_bytes: bool = True,
    root: Path | None = None,
) -> None:
    """Check the pool, optionally deferring byte checks to the batch reader."""
    if root is not None:
        data = root / "datasets"
        lock = checked_plan(data)
        if raw != data / "all/raw" or any(
            manifest[k] != v for k, v in lock.items()
        ):
            raise ValueError("Changed full training plan")
        _check_holdouts(manifest["sessions"], recording_pool.holdouts(data))
    expected = frozenset(
        f"train/{key}{suffix}.npz"
        for key in manifest["sessions"]
        for suffix in ("", "--1")
    )
    if (
        manifest["training_only"] is not True
        or manifest["evaluation_only"] is not False
        or manifest["reverse"] is not True
        or not expected
        or expected != manifest["raw_files"].keys()
        or manifest["steps"]
        != 2 * sum(row["steps"] for row in manifest["sessions"].values())
        or any(
            row["split"] != "train"
            or row["source"] not in manifest["items"]
            or set(row["playing_steps"]) != {name, name + "--1"}
            or row["steps"] < 1
            or any(
                not 0 <= count <= row["steps"]
                for count in row["playing_steps"].values()
            )
            for name, row in manifest["sessions"].items()
        )
        or expected
        != {p.relative_to(raw).as_posix() for p in raw.rglob("*.npz")}
    ):
        raise ValueError("Invalid training pool")
    if not verify_bytes:
        for path, digest in manifest["raw_files"].items():
            files.relative_path(path)
            if not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("Invalid raw SHA-256")
        return
    files.verify(
        raw,
        (files.FileEntry(k, v) for k, v in manifest["raw_files"].items()),
        expected_paths=expected,
    )


def batches(identity: Record, digest: str) -> Iterator[tuple[str, Record]]:
    """Reproduce the fixed intake order even from a sorted JSON lock."""
    for source in _ORDER:
        if source not in identity["items"]:
            continue
        items = identity["items"][source]
        width = 4 if source == "turn" else 1
        for start in range(0, len(items), width):
            yield f"{source}-{start:04d}", {
                "source": source,
                "items": items[start : start + width],
                "revision": identity["revisions"][source],
                "repo": identity["repositories"][source],
                "plan": digest,
            }


def build(
    api: Any,
    library: Any,
    root: Path,
    sources: str,
    max_batches: int | None = None,
) -> Record | None:
    """Resume batches and publish after deduplication."""
    if sources not in ("all", "cc-by") or (
        max_batches is not None and max_batches < 1
    ):
        raise ValueError("Invalid corpus request")
    data = root / "datasets"
    dest = data / ("all" if sources == "all" else "all-cc-by")
    identity = plan(api, data, sources)
    held = recording_pool.holdouts(data)
    raw = dest / "raw"
    if any(
        path.is_symlink()
        for path in (
            dest,
            raw,
            raw / "train",
            dest / "staging",
            dest / "plan.json",
        )
    ):
        raise ValueError("Unsafe training destination")
    if (raw / "manifest.json").exists():
        saved = json.loads(
            files.contained_file(raw, "manifest.json").read_bytes()
        )
        if any(saved[k] != v for k, v in identity.items()):
            raise ValueError("Changed corpus plan")
        _check_holdouts(saved["sessions"], held)
        verify(raw, saved)
        return dict(saved)
    staging = dest / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    lock = dest / "plan.json"
    if lock.exists():
        if json.loads(lock.read_bytes()) != identity:
            raise ValueError("Changed corpus plan")
    else:
        files.write_json(lock, identity)
    rows: Record = {}
    requests = batches(identity, json_io.digest_file(lock))
    for number, (name, request) in enumerate(requests, 1):
        if max_batches is not None and number > max_batches:
            return None
        part = _batch(api, library, staging / name, request, held)
        if rows.keys() & part.keys():
            raise ValueError("Repeated source key across batches")
        rows.update(dict(sorted(part.items())))
        print(
            "batch",
            number,
            request["source"],
            len(part),
            "recordings",
            flush=True,
        )
    if sources == "cc-by":
        rows.update(_turn_exclusions(data))
    return _publish(dest, rows, held, identity)


def main() -> None:
    """Accept the data-runtime read token only via standard input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--sources", choices=("all", "cc-by"), default="all")
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()
    api = extra_corpora.colab_client(parser)
    if (
        args.root.resolve()
        != Path("/content/drive/MyDrive/Minifield/LFM-Turn-Detection").resolve()
    ):
        parser.error("Expected the mounted experiment root")
    try:
        result = build(
            api,
            importlib.import_module("soundfile"),
            args.root,
            args.sources,
            args.max_batches,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # HTTP exceptions may include sensitive request data.
        raise RuntimeError(
            f"Corpus staging failed ({type(exc).__name__})"
        ) from None
    if result:
        counts = {
            k: result[k]
            for k in (
                "source_counts",
                "steps",
                "shared_speakers",
                "training_pairs",
            )
        }
        counts["excluded_recordings"] = len(result["excluded_recordings"])
        print(counts, flush=True)


if __name__ == "__main__":
    main()
