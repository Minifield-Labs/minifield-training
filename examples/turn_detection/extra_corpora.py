"""Sample pinned otoSpeech evaluation sources on the Colab data runtime."""

import argparse
import collections
import dataclasses
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

import numpy as np
import numpy.typing as npt

from examples.turn_detection import corpus
from minifield_training.artifacts import files
from minifield_training.core import json_io

SOURCES = {
    "turn": "otoearth/otoSpeech-full-duplex-turn-104h",
    "processed": "otoearth/otoSpeech-full-duplex-processed-141h",
    "v2": "otoearth/otoSpeech-full-duplex-task-oriented-v2",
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

    def get(self, name: str) -> Path:
        """Use only explicit paths from the source inventory."""
        return Path(
            self.api.hf_hub_download(
                repo_id=SOURCES[self.source],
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


def probe(api: Any, soundfile: Any, output: Path) -> None:
    """Record pinned paths and nonlexical structure, isolating gate failures."""
    output.mkdir(parents=True, exist_ok=True)
    reports: dict[str, dict[str, Any]] = {}
    for source, repo in SOURCES.items():
        try:
            info = api.dataset_info(repo_id=repo)
            listing = inventory(source, [s.rfilename for s in info.siblings])
            with tempfile.TemporaryDirectory() as scratch:
                hub = Hub(api, source, info.sha, Path(scratch))
                schema = _inspect(hub, listing[0], soundfile)
            reports[source] = dict(
                repo=repo, revision=info.sha, items=listing, schema=schema
            )
            print(source, info.sha, len(listing), schema, flush=True)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # A gated request may embed credentials in transport diagnostics.
            reports[source] = {"error": type(exc).__name__}
            print(source, type(exc).__name__, flush=True)
    files.write_json(output / "probe.json", reports)


_TARGETS = {
    "Floor-taking Competitive Interruption": 3,
    "Floor-taking Cooperative Interruption": 3,
    "Acknowledgement Backchannel": 4,
    "Continuer Backchannel": 4,
}


def sparse_labels(
    track: list[Event], playing: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.int32], list[dict[str, Any]]]:
    """Keep one supported, unambiguous playback interval per cue."""
    labels = np.full(playing.size, -1, dtype=np.int32)
    spans: list[dict[str, Any]] = []
    touched = np.zeros(playing.size, dtype=np.int32)
    for cue in track:
        # Account for 1 ms causal FIR group delay. Cues are half-open.
        touched[(cue.start + 1) // 320 : cue.stop // 320 + 1] += 1
    for cue in track:
        start, end = cue.start + 1, cue.stop + 1
        if cue.kind not in _TARGETS or start >= 320 * len(playing):
            continue
        # Prefer maximum available cue evidence, then the earliest interval.
        candidates = [
            (min(end, (i + 1) * 320) - max(start, i * 320), -i)
            for i in range(start // 320, min((end + 319) // 320, len(playing)))
            if playing[i] and touched[i] == 1
        ]
        overlap, negative = max(candidates, default=(0, 0))
        step = -negative
        selected = 2 * overlap >= min(320, end - start)
        if selected:
            labels[step] = _TARGETS[cue.kind]
        spans.append(
            {**dataclasses.asdict(cue), "step": step if selected else None}
        )
    return labels, spans


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


@dataclasses.dataclass
class _Sample:
    """Track exclusions and write paired perspectives to a single split."""

    directory: Path
    excluded: set[str]
    pairs: set[tuple[str, ...]]
    old_ids: set[str]
    seed: int
    seconds: int | None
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
        if key in self.excluded:
            self.skipped["session"] += 1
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
            "split": "test",
            "source": source,
            "item": item,
            "session_hash": _digest(key),
            "speakers": [_digest(x) for x in pair],
            "playing_steps": {},
            "events": {},
            "source_rate": rate,
            "steps": (len(pcm) - 240) // 5120,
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


def _annotated(hub: Hub, soundfile: Any, key: str, sample: _Sample) -> None:
    meta = json.loads(hub.get(key + "/metadata.json").read_bytes())
    if str(meta["task_id"]) != key:
        raise ValueError("Task identifier does not match conversation folder")
    pair = str(meta["speaker_1_actor_id"]), str(meta["speaker_2_actor_id"])
    if not all(pair) or pair[0] == pair[1]:
        raise ValueError("Expected a pair of distinct actor IDs")
    if not sample.eligible(key, pair):
        return
    tracks = []
    audio = []
    for i in (1, 2):
        path = f"{key}/speaker_{i}_"
        tracks.append(events(hub.get(path + "annotation_a.srt").read_bytes()))
        pcm, rate = _read_audio(
            soundfile, hub.get(path + "audio.wav"), 1, sample.seconds
        )
        if rate != 48000:
            raise ValueError("Expected 48 kHz speaker tracks")
        audio.append(pcm)
    sample.write(
        hub.source,
        key,
        key,
        pair,
        np.concatenate(audio, axis=1),
        48000,
        (tracks[0], tracks[1]),
    )


def _shard(
    hub: Hub, soundfile: Any, item: str, sample: _Sample, quota: int
) -> None:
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
            wave, rate = _read_audio(
                soundfile, io.BytesIO(payload), 2, sample.seconds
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
    reports = json.loads(probe_path.read_text(encoding="utf-8"))
    original = files.contained_file(raw, "manifest.json")
    training = json.loads(original.read_text(encoding="utf-8"))["sessions"]
    pairs = {
        tuple(sorted(str(s) for s in row["speakers"]))
        for row in training.values()
    }
    with tempfile.TemporaryDirectory(dir=output) as temp:
        staging = Path(temp) / "raw"
        recordings = staging / "test"
        recordings.mkdir(parents=True)
        sample = _Sample(
            recordings,
            set(training),
            pairs,
            {s for pair in pairs for s in pair},
            seed,
            seconds,
        )
        totals = {}
        for source, repo in SOURCES.items():
            report = reports[source]
            if "error" in report:
                print(source, "unavailable", report["error"], flush=True)
                continue
            if report["repo"] != repo or not re.fullmatch(
                "[0-9a-f]{40}", report["revision"]
            ):
                raise ValueError("Invalid dataset pin")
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
                        _shard(hub, soundfile, item, sample, quota)
            totals[source] = len(sample.sessions) - previous
            if totals[source] == 0:
                raise ValueError(f"No disjoint recordings in {source}")
        if not totals:
            raise ValueError("No approved sources available")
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
        staging.rename(destination)
        print(json_io.canonical(summary), flush=True)


def main() -> None:
    """Read the explicit data-stage credential only from standard input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe", "sample"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    if not Path("/content").is_dir():
        parser.error("Use the Colab data runtime")
    token = sys.stdin.read().strip()
    if not token:
        parser.error("Missing read token on stdin")
    # Optional dependencies live only in the Colab data environment.
    soundfile = importlib.import_module("soundfile")
    api = importlib.import_module("huggingface_hub").HfApi(token=token)
    if args.action == "probe":
        probe(api, soundfile, args.output)
    elif args.raw is None:
        parser.error("Provide the original --raw cache")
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
