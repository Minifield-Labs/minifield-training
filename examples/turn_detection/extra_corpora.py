"""Sample pinned otoSpeech evaluation sources on the Colab data runtime."""

import argparse
import collections
import dataclasses
import importlib
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

import numpy as np
import numpy.typing as npt

from examples.turn_detection import challenge_sample
from examples.turn_detection import corpus
from examples.turn_detection import cue_inventory
from minifield_training.artifacts import files
from minifield_training.core import json_io

SOURCES = {
    "turn": "otoearth/otoSpeech-full-duplex-turn-104h",
    "processed": "otoearth/otoSpeech-full-duplex-processed-141h",
    "v2": "otoearth/otoSpeech-full-duplex-task-oriented-v2",
}
REVISIONS = {
    "turn": "928cf987c9f81756850e039d6ceb599fdb1c340f",
    "processed": "4317d8e3c84347d38bfe4afda86002c6cb4bad28",
    "v2": "352cd782f344d3ddc05e248cd6f71e07bca1715e",
}
_TIME = re.compile(r"(\d{2}):([0-5]\d):([0-5]\d)[,.](\d{3})")


@dataclasses.dataclass(frozen=True)
class Event:
    """One annotated interval in milliseconds without transcript content."""

    start: int
    stop: int
    kind: str


def _millis(value: str) -> int:
    match = _TIME.fullmatch(value.strip())
    if not match:
        raise ValueError("Invalid SRT time")
    h, m, s, ms = map(int, match.groups())
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def events(payload: bytes) -> list[Event]:
    """Keep only timing and bracketed labels from the annotation track."""
    result = []
    text = payload.decode("utf-8-sig").replace("\r\n", "\n").strip()
    for block in re.split(r"\n[ \t]*\n+", text):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit():
            raise ValueError("Invalid SRT entry")
        start, stop = map(_millis, lines[1].split("-->"))
        label = re.match(r"\s*\[([^\]]+)\]", lines[2])
        if not label or start >= stop:
            raise ValueError("Invalid annotated event")
        result.append(Event(start, stop, label[1]))
    return result


def inventory(source: str, names: list[str]) -> list[str]:
    """Select conversation folders or training shards, excluding assets."""
    if source == "turn":
        paths = set(names)
        required = [
            f"speaker_{i}_{suffix}"
            for i in (1, 2)
            for suffix in ("audio.wav", "annotation_a.srt")
        ]
        entries = [
            name.split("/")[0]
            for name in names
            if name.count("/") == 1
            and name.endswith("/metadata.json")
            and all(f"{Path(name).parent}/{leaf}" in paths for leaf in required)
        ]
    else:
        entries = [
            name
            for name in names
            if name.endswith(".tar")
            and not name.startswith(("artifacts/", "resources/"))
        ]
    if not entries:
        raise ValueError(f"No eligible {source} files")
    return sorted(files.relative_path(name).as_posix() for name in entries)


@dataclasses.dataclass(frozen=True)
class Hub:
    """Access one pinned corpus in temporary Colab storage."""

    api: Any
    source: str
    revision: str
    directory: Path
    repository: str | None = None

    def get(self, name: str) -> Path:
        """Use only explicit paths from the source inventory."""
        return Path(
            self.api.hf_hub_download(
                repo_id=self.repository or SOURCES[self.source],
                filename=files.relative_path(name).as_posix(),
                repo_type="dataset",
                revision=self.revision,
                local_dir=str(self.directory),
            )
        )


def _inspect(hub: Hub, key: str, soundfile: Any) -> dict[str, Any]:
    if hub.source == "turn":
        meta = json.loads(hub.get(key + "/metadata.json").read_bytes())
        counts = collections.Counter(
            e.kind
            for i in (1, 2)
            for e in events(
                hub.get(f"{key}/speaker_{i}_annotation_a.srt").read_bytes()
            )
        )
        return {"fields": sorted(meta), "events": dict(counts)}
    path = hub.get(key)
    _, payload = next(corpus.members([path], ".json"))
    meta = json.loads(payload)
    _, audio = next(corpus.members([path], ".flac"))
    with soundfile.SoundFile(io.BytesIO(audio)) as stream:
        details = {"rate": stream.samplerate, "channels": stream.channels}
    people = meta.get("speakers")
    return {
        **details,
        "fields": sorted(meta),
        "speaker_fields": sorted(people[0])
        if isinstance(people, list) and people
        else [],
    }


def pinned_reports(path: Path) -> dict[str, dict[str, Any]]:
    """Read the immutable probe inventory, allowing incomplete probes."""
    reports: dict[str, dict[str, Any]] = json.loads(path.read_bytes())
    if not isinstance(reports, dict) or set(reports) != set(SOURCES):
        raise ValueError("Unexpected probe inventory")
    for source, row in reports.items():
        if not isinstance(row, dict):
            raise ValueError("Invalid probe record")
        if set(row) == {"error"} and isinstance(row["error"], str):
            continue
        if (
            row.get("repo") != SOURCES[source]
            or row.get("revision") != REVISIONS[source]
            or not isinstance(row.get("schema"), dict)
            or not isinstance(row.get("items"), list)
            or not row["items"]
            or "error" in row
        ):
            raise ValueError(
                f"Expected pinned {source} probe. Use a fresh root"
            )
    return reports


def probe(api: Any, soundfile: Any, output: Path) -> None:
    """Record pinned paths and nonlexical structure, isolating gate failures."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "probe.json"
    reports = (
        pinned_reports(files.contained_file(output, path.name))
        if path.exists()
        else {}
    )
    if reports and all("error" not in row for row in reports.values()):
        return
    if output.is_symlink() or any(
        p != path or p.is_symlink() for p in output.iterdir()
    ):
        raise ValueError("Probe has downstream files. Use a fresh root")
    source_errors: tuple[type[Exception], ...] = (
        OSError,
        ValueError,
        *_hub_errors(),
    )
    for source, repo in SOURCES.items():
        if source in reports and "error" not in reports[source]:
            continue
        try:
            revision = REVISIONS[source]
            info = api.dataset_info(repo_id=repo, revision=revision)
            if info.sha != revision:
                raise ValueError("Dataset revision mismatch")
            listing = inventory(source, [s.rfilename for s in info.siblings])
            with tempfile.TemporaryDirectory() as scratch:
                hub = Hub(api, source, info.sha, Path(scratch))
                schema = _inspect(hub, listing[0], soundfile)
            reports[source] = dict(
                repo=repo, revision=info.sha, items=listing, schema=schema
            )
            print(source, info.sha, len(listing), schema, flush=True)
        except source_errors as exc:
            reports[source] = {"error": type(exc).__name__}
            print(source, type(exc).__name__, flush=True)
        except Exception as exc:
            raise RuntimeError(
                f"Corpus probe failed ({type(exc).__name__})"
            ) from None
    files.write_json(path, reports)


def _hub_errors() -> tuple[type[Exception], ...]:
    """Load transport errors only when probing a remote dataset."""
    httpx = importlib.import_module("httpx")
    hub = importlib.import_module("huggingface_hub.errors")
    return (
        httpx.HTTPError,
        httpx.InvalidURL,
        hub.HfHubHTTPError,
        *(
            getattr(hub, name)
            for name in ("XetError", "XetDownloadError")
            if hasattr(hub, name)
        ),
    )


_TARGETS = cue_inventory.TARGETS


def sparse_labels(
    track: list[Event], playing: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.int32], list[dict[str, Any]]]:
    """Keep one supported, unambiguous playback interval per cue."""
    labels = np.full(playing.size, -1, dtype=np.int32)
    spans: list[dict[str, Any]] = []
    touched = np.zeros(playing.size, dtype=np.int32)
    aligned = []
    for cue in track:
        start = cue.start + corpus.FIR_DELAY_MS
        end = cue.stop + corpus.FIR_DELAY_MS
        first = start // 320
        last = (end - 1) // 320
        touched[first : last + 1] += 1
        if cue.kind in _TARGETS and first < len(playing):
            aligned.append((cue, start, end, first))
    for cue, start, end, first in aligned:
        span = {**dataclasses.asdict(cue), "step": None}
        for i in range(first, min(first + 2, len(playing))):
            overlap = min(end, (i + 1) * 320) - max(start, i * 320)
            if (
                playing[i]
                and touched[i] == 1
                and 2 * overlap >= min(320, end - start)
            ):
                labels[i] = _TARGETS[cue.kind]
                span["step"] = i
                break
        spans.append(span)
    return labels, spans


_digest = challenge_sample.digest


@dataclasses.dataclass
class Sample:
    """Track exclusions and write paired perspectives to a single split."""

    directory: Path
    excluded: set[str]
    pairs: set[tuple[str, ...]]
    old_ids: set[str]
    seed: int
    seconds: int | None
    split: str = "test"
    blocked_sessions: set[str] = dataclasses.field(default_factory=set)
    blocked_speakers: set[str] = dataclasses.field(default_factory=set)
    seen: set[str] = dataclasses.field(default_factory=set)
    sessions: dict[str, dict[str, Any]] = dataclasses.field(
        default_factory=dict
    )
    skipped: collections.Counter[str] = dataclasses.field(
        default_factory=collections.Counter
    )

    def order(self, name: str) -> str:
        """Order independent of the source filesystem."""
        return _digest(f"{self.seed}:{name}")

    def eligible(self, key: str, pair: corpus.Speakers) -> bool:
        """Reject prior IDs and either direction of a prior pair."""
        if key in self.excluded or _digest(key) in self.blocked_sessions:
            self.skipped["session"] += 1
        elif any(_digest(x) in self.blocked_speakers for x in pair):
            self.skipped["speaker"] += 1
        elif tuple(sorted(pair)) in self.pairs:
            self.skipped["pair"] += 1
        else:
            return True
        return False

    def write(
        self,
        source: str,
        item: str,
        key: str,
        pair: corpus.Speakers,
        stereo: corpus.Samples,
        rate: int,
        tracks: tuple[list[Event], list[Event]],
    ) -> None:
        """Preserve channel order and project sparse annotations."""
        if self.seconds:
            stereo = stereo[: self.seconds * rate]
        pcm = corpus.resample(stereo, rate)
        name = source + "-" + _digest(key)[:24]
        record: dict[str, Any] = {
            "split": self.split,
            "source": source,
            "item": item,
            "session_hash": _digest(key),
            "speakers": [_digest(x) for x in pair],
            "playing_steps": {},
            "events": {},
            "source_rate": rate,
            "steps": corpus.step_count(len(pcm)),
            "prior_speaker_count": len(set(pair) & self.old_ids),
        }
        for channel, track in enumerate(tracks):
            stem = name + ("--1" if channel else "")
            playing = corpus.playback(pcm[:, 1 - channel])
            labels, events_ = sparse_labels(track, playing)
            with (self.directory / f"{stem}.npz").open("xb") as out:
                np.savez(
                    out, pcm=pcm[:, channel], playing=playing, labels=labels
                )
            record["playing_steps"][stem] = int(playing.sum())
            record["events"][stem] = events_
        self.sessions[name] = record
        self.excluded.add(key)
        self.seen.update(pair)
        self.pairs.add(tuple(sorted(pair)))
        print(source, len(self.sessions), record["steps"], "steps", flush=True)


def _read_audio(
    soundfile: Any,
    path: Path | io.BytesIO,
    channels: int,
    seconds: int | None,
) -> tuple[corpus.Samples, int]:
    with soundfile.SoundFile(path) as f:
        if (
            f.channels != channels
            or f.samplerate not in (44100, 48000)
            or not 0 < len(f) <= 3600 * f.samplerate
        ):
            raise ValueError("Unexpected recording geometry")
        limit = seconds * f.samplerate if seconds else -1
        return (
            f.read(frames=limit, dtype="float32", always_2d=True),
            f.samplerate,
        )


def turn_actors(hub: Hub, key: str) -> tuple[str, str]:
    """Validate task identity and read channel-ordered actor IDs."""
    meta = json.loads(hub.get(key + "/metadata.json").read_bytes())
    if str(meta["task_id"]) != key:
        raise ValueError("Task identifier does not match conversation folder")
    pair = str(meta["speaker_1_actor_id"]), str(meta["speaker_2_actor_id"])
    if not all(pair) or pair[0] == pair[1]:
        raise ValueError("Expected a pair of distinct actor IDs")
    return pair


def stereo_recording(
    soundfile: Any,
    hub: Hub,
    key: str,
    payload: bytes | None = None,
    *,
    seconds: int | None = None,
) -> tuple[corpus.Samples, int]:
    """Decode stereo FLAC or both synchronized WAV channels."""
    if payload is not None:
        return _read_audio(soundfile, io.BytesIO(payload), 2, seconds)
    channels = []
    for i in (1, 2):
        pcm, rate = _read_audio(
            soundfile, hub.get(f"{key}/speaker_{i}_audio.wav"), 1, seconds
        )
        if rate != 48000:
            raise ValueError("Expected 48 kHz speaker tracks")
        channels.append(pcm)
    return np.concatenate(channels, axis=1), 48000


def _annotated(
    hub: Hub,
    soundfile: Any,
    key: str,
    sample: Sample,
    *,
    retain_annotations: bool = False,
) -> None:
    pair = turn_actors(hub, key)
    if not sample.eligible(key, pair):
        return
    tracks = []
    annotations = []
    for i in (1, 2):
        path = f"{key}/speaker_{i}_"
        annotation = hub.get(path + "annotation_a.srt")
        tracks.append(events(annotation.read_bytes()))
        if retain_annotations:
            annotations.append(
                {
                    "sha256": json_io.digest_file(annotation),
                    "cues": [dataclasses.asdict(e) for e in tracks[-1]],
                }
            )
    wave, rate = stereo_recording(soundfile, hub, key, seconds=sample.seconds)
    sample.write(
        hub.source,
        key,
        key,
        pair,
        wave,
        rate,
        (tracks[0], tracks[1]),
    )
    if retain_annotations:
        sample.sessions["turn-" + _digest(key)[:24]][
            "annotations"
        ] = annotations


def sample_shard(
    hub: Hub, soundfile: Any, item: str, sample: Sample, quota: int
) -> None:
    """Select eligible pairs by seeded priority and decode their audio."""
    shard = hub.get(item)
    pairs = {
        key: corpus.speaker_ids(data)
        for key, data in corpus.members([shard], ".json")
    }

    def priority(key: str) -> tuple[int, int, str]:
        ids = set(pairs[key])
        return (
            len(ids & sample.old_ids),
            len(ids & sample.seen),
            sample.order(key),
        )

    chosen: dict[str, corpus.Speakers] = {}
    for key in sorted(pairs, key=priority):
        pair = pairs[key]
        if sample.eligible(key, pair) and tuple(sorted(pair)) not in {
            tuple(sorted(x)) for x in chosen.values()
        }:
            chosen[key] = pair
            if len(chosen) == quota:
                break
    for key, payload in corpus.members([shard], ".flac"):
        if key in chosen:
            wave, rate = stereo_recording(
                soundfile, hub, key, payload, seconds=sample.seconds
            )
            sample.write(
                hub.source, item, key, chosen.pop(key), wave, rate, ([], [])
            )
            if not chosen:
                return
    if chosen:
        raise ValueError("Missing selected FLACs")


def sample_sources(
    api: Any,
    soundfile: Any,
    output: Path,
    raw: Path,
    *,
    count: int,
    seed: int,
    seconds: int | None,
) -> None:
    """Select complete speaker pairs using a pinned probe and fixed seed."""
    if count < 1 or (seconds is not None and seconds < 1):
        raise ValueError("Positive sample count and duration required")
    destination = output / "raw"
    if destination.exists():
        raise ValueError("Use a fresh output root")
    probe_path = files.contained_file(output, "probe.json")
    reports = pinned_reports(probe_path)
    if any("error" in row for row in reports.values()):
        raise ValueError("Retry the failed probe before sampling")
    original = files.contained_file(raw, "manifest.json")
    training = json.loads(original.read_text(encoding="utf-8"))["sessions"]
    pairs = {
        tuple(sorted(str(s) for s in row["speakers"]))
        for row in training.values()
    }
    with files.staged_directory(destination) as staging:
        recordings = staging / "test"
        recordings.mkdir(parents=True)
        sample = Sample(
            recordings,
            set(training),
            pairs,
            {s for pair in pairs for s in pair},
            seed,
            seconds,
        )
        totals = {}
        for source in SOURCES:
            report = reports[source]
            items = sorted(report["items"], key=sample.order)
            previous = len(sample.sessions)
            for index, item in enumerate(items):
                remaining = count - (len(sample.sessions) - previous)
                if remaining <= 0:
                    break
                with tempfile.TemporaryDirectory() as scratch:
                    hub = Hub(api, source, report["revision"], Path(scratch))
                    if source == "turn":
                        _annotated(hub, soundfile, item, sample)
                    else:
                        quota = math.ceil(remaining / (len(items) - index))
                        sample_shard(hub, soundfile, item, sample, quota)
            totals[source] = len(sample.sessions) - previous
            if totals[source] == 0:
                raise ValueError(f"No disjoint recordings in {source}")
        summary = {
            "source_counts": totals,
            "skipped": dict(sample.skipped),
            "seed": seed,
            "requested_per_source": count,
            "seconds": seconds,
            "probe_sha256": json_io.digest_file(probe_path),
            "excluded_sha256": json_io.digest_file(original),
            "revisions": {s: reports[s]["revision"] for s in totals},
            "evaluation_only": True,
            "reverse": True,
            "split_counts": {"test": len(sample.sessions)},
        }
        files.write_json(
            staging / "manifest.json", {**summary, "sessions": sample.sessions}
        )
    print(json_io.canonical(summary), flush=True)


_FORMAT = "minifield.turn-onsets/1"


def _binding(output: Path) -> tuple[dict[str, str], dict[str, Any]]:
    probe_path = files.contained_file(output, "probe.json")
    raw_path = files.contained_file(output, "raw/manifest.json")
    probe_hash = json_io.digest_file(probe_path)
    report = json.loads(probe_path.read_bytes())["turn"]
    raw = json.loads(raw_path.read_bytes())
    revision = report["revision"]
    if (
        report["repo"] != SOURCES["turn"]
        or not re.fullmatch("[0-9a-f]{40}", revision)
        or raw["probe_sha256"] != probe_hash
        or raw["revisions"]["turn"] != revision
        or not raw["evaluation_only"]
        or not raw["reverse"]
    ):
        raise ValueError("Invalid annotation source")
    items = set(report["items"])
    inventory_: dict[str, Any] = {}
    for name, row in raw["sessions"].items():
        source = row["source"]
        if (
            source not in SOURCES
            or row["split"] != "test"
            or name != source + "-" + row["session_hash"][:24]
            or not re.fullmatch("[0-9a-f]{64}", row["session_hash"])
            or set(row["playing_steps"]) != {name, name + "--1"}
            or (
                source == "turn"
                and (
                    row["item"] not in items
                    or _digest(row["item"]) != row["session_hash"]
                )
            )
        ):
            raise ValueError("Invalid held-out session")
        for stem in (name, name + "--1"):
            inventory_[stem] = row
    if not inventory_ or len(inventory_) != 2 * raw["split_counts"]["test"]:
        raise ValueError("Incomplete onset inventory")
    return {
        "format": _FORMAT,
        "raw_sha256": json_io.digest_file(raw_path),
        "probe_sha256": probe_hash,
        "revision": revision,
    }, inventory_


def onsets(
    output: Path, *, verify_raw: bool = False
) -> dict[str, npt.NDArray[np.int32]]:
    """Load an immutable onset sidecar tied to the sampled raw manifest."""
    binding, index = _binding(output)
    root = output / "onsets"
    manifest = files.read_json(root, "manifest.json")
    path = files.contained_file(root, "labels.json")
    if (
        any(manifest[k] != v for k, v in binding.items())
        or json_io.digest_file(path) != manifest["labels_sha256"]
    ):
        raise ValueError("Onset sidecar checksum mismatch")
    rows = json.loads(path.read_bytes())
    if (
        rows.keys() != index.keys()
        or manifest["raw_files"].keys() != index.keys()
    ):
        raise ValueError("Wrong onset sessions")
    result = {}
    for stem, record in index.items():
        if verify_raw:
            path = files.contained_file(output, f"raw/test/{stem}.npz")
            if json_io.digest_file(path) != manifest["raw_files"][stem]:
                raise ValueError("Raw recording checksum mismatch")
        labels = np.full(record["steps"], -1, np.int32)
        for span in rows[stem]["events"]:
            step = span["step"]
            if step is None:
                continue
            if (
                record["source"] != "turn"
                or not 0 <= step < len(labels)
                or step - (span["start"] + 1) // 320 not in (0, 1)
                or labels[step] != -1
            ):
                raise ValueError("Invalid onset step")
            labels[step] = _TARGETS[span["kind"]]
        result[stem] = labels
    return result


def _timeline(
    hub: Hub, stem: str, row: dict[str, Any], playing: npt.NDArray[np.bool_]
) -> tuple[list[dict[str, Any]], str | None]:
    if (
        playing.shape != (row["steps"],)
        or playing.dtype != np.bool_
        or playing.sum() != row["playing_steps"][stem]
    ):
        raise ValueError("Playback timeline changed")
    if row["source"] != "turn":
        return [], None
    channel = 2 if stem.endswith("--1") else 1
    item = row["item"]
    if "annotations" in row:
        track = row["annotations"][channel - 1]
        checksum = str(track["sha256"])
        cues = [Event(**e) for e in track["cues"]]
    else:
        path = hub.get(f"{item}/speaker_{channel}_annotation_a.srt")
        checksum = json_io.digest_file(path)
        cues = events(path.read_bytes())
    _, spans = sparse_labels(cues, playing)
    previous = row["events"][stem]
    if len(previous) != len(spans) or any(
        {**a, "step": b["step"]} != b
        for a, b in zip(previous, spans, strict=True)
    ):
        raise ValueError("Annotation timeline changed")
    return spans, checksum


def _changes(
    previous: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    labels: npt.NDArray[np.int32],
    counts: dict[str, Any],
) -> None:
    old = np.full(labels.shape, -1, np.int32)
    new = old.copy()
    for left, right in zip(previous, spans, strict=True):
        kind = left["kind"]
        code = _TARGETS[kind]
        a, b = left["step"], right["step"]
        counts["supported"][kind] += 1
        if a is not None:
            old[a] = code
            counts["class_before"][str(code)] += 1
            if a > (left["start"] + 1) // 320 + 1:
                counts["late_removed"] += 1
        if b is not None:
            new[b] = code
            counts["selected"][kind] += 1
            counts["class_after"][str(code)] += 1
        if a != b:
            key = "added" if a is None else "dropped" if b is None else "moved"
            counts[key] += 1
    if not np.array_equal(labels, old):
        raise ValueError("Original labels differ from sampled cues")
    counts["changed_steps"] += int(np.count_nonzero(old != new))


def realign(api: Any, output: Path) -> None:
    """Fetch pinned SRT tracks only and leave the original cache immutable."""
    destination = output / "onsets"
    if destination.exists():
        print(
            "Verified onset sessions",
            len(onsets(output, verify_raw=True)),
            flush=True,
        )
        return
    binding, index = _binding(output)
    rows = {}
    hashes = {}
    counts: dict[str, Any] = {
        "class_before": {"3": 0, "4": 0},
        "class_after": {"3": 0, "4": 0},
        "supported": dict.fromkeys(_TARGETS, 0),
        "selected": dict.fromkeys(_TARGETS, 0),
        "changed_steps": 0,
        "late_removed": 0,
        "added": 0,
        "dropped": 0,
        "moved": 0,
    }
    with tempfile.TemporaryDirectory() as scratch:
        hub = Hub(api, "turn", binding["revision"], Path(scratch))
        for stem, row in index.items():
            raw = files.contained_file(output, f"raw/test/{stem}.npz")
            hashes[stem] = json_io.digest_file(raw)
            with np.load(raw, allow_pickle=False) as data:
                playing = data["playing"]
                labels = data["labels"]
            spans, checksum = _timeline(hub, stem, row, playing)
            _changes(row["events"][stem], spans, labels, counts)
            rows[stem] = {"events": spans, "annotation_sha256": checksum}
    with files.staged_directory(destination) as staging:
        path = staging / "labels.json"
        files.write_json(path, rows)
        manifest = {
            **binding,
            "labels_sha256": json_io.digest_file(path),
            "sessions": len(rows),
            "raw_files": hashes,
            **counts,
        }
        files.write_json(staging / "manifest.json", manifest)
    print(json_io.canonical({"sessions": len(rows), **counts}), flush=True)


def scan_inventory(api: Any, output: Path) -> None:
    """Compare all pinned turn annotations to the existing sample."""
    binding, index = _binding(output)
    current = {row["item"] for row in index.values() if row["source"] == "turn"}
    items = files.read_json(output, "probe.json")["turn"]["items"]
    with tempfile.TemporaryDirectory() as scratch:
        hub = Hub(api, "turn", binding["revision"], Path(scratch))

        def read(name: str) -> list[str]:
            return [e.kind for e in events(hub.get(name).read_bytes())]

        cue_inventory.scan(output / "inventory", binding, items, current, read)


def challenge(
    api: Any, soundfile: Any, output: Path, raw: Path, count: int, seed: int
) -> None:
    """Keep the separate interruption sample out of both earlier sets."""
    binding, _ = _binding(output)
    destination = output.parent / "challenge"
    if destination.resolve() in (output.resolve(), raw.resolve()):
        raise ValueError("Challenge requires a separate output")
    with tempfile.TemporaryDirectory() as scratch:
        hub = Hub(api, "turn", binding["revision"], Path(scratch))

        def actors(key: str) -> tuple[str, str]:
            time.sleep(0.7)
            first, second = turn_actors(hub, key)
            return _digest(first), _digest(second)

        plan = challenge_sample.freeze(
            output, raw, binding, actors, count, seed
        )

    def fetch(directory: Path, key: str) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as temp:
            task = Hub(api, "turn", binding["revision"], Path(temp))
            sample = Sample(directory, set(), set(), set(), seed, None)
            _annotated(task, soundfile, key, sample, retain_annotations=True)
            return next(iter(sample.sessions.values()))

    challenge_sample.publish(destination, plan, fetch)
    realign(api, destination)


def colab_client(parser: argparse.ArgumentParser) -> Any:
    """Accept an explicit read token through stdin on the data runtime."""
    if not Path("/content").is_dir():
        parser.error("Use the Colab data runtime")
    token = sys.stdin.read().strip()
    if not token:
        parser.error("Missing read token on stdin")
    return importlib.import_module("huggingface_hub").HfApi(token=token)


def main() -> None:
    """Read the explicit data-stage credential only from standard input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("probe", "sample", "realign", "inventory", "challenge"),
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    api = colab_client(parser)
    if args.action == "inventory":
        scan_inventory(api, args.output)
        return
    if args.action == "realign":
        realign(api, args.output)
        return
    soundfile = importlib.import_module("soundfile")
    if args.action == "probe":
        probe(api, soundfile, args.output)
    elif args.raw is None:
        parser.error("Provide the original --raw cache")
    elif args.action == "challenge":
        if args.seconds is not None:
            parser.error("Challenge requires complete recordings")
        challenge(api, soundfile, args.output, args.raw, args.count, args.seed)
    else:
        sample_sources(
            api,
            soundfile,
            args.output,
            args.raw,
            count=args.count,
            seed=args.seed,
            seconds=args.seconds,
        )


if __name__ == "__main__":
    main()
