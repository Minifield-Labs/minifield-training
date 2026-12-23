"""Prepare clean, channel-separated otoSpeech sessions without extraction."""

from collections.abc import Callable, Iterator, Sequence
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import numpy.typing as npt
from scipy import signal  # type: ignore[import-untyped]

from minifield_training.artifacts import files
from minifield_training.core import json_io

type Samples = npt.NDArray[np.float32]
type Decoder = Callable[[bytes], tuple[Samples, int]]
type Speakers = tuple[str, str]
_STEP = 5120
_TAIL = 240
_SPLITS = ("train", "validation", "test")


def _speakers(data: bytes) -> Speakers:
    entries = json_io.object_map(json.loads(data)).get("speakers")
    if not isinstance(entries, list) or len(entries) != 2:
        raise ValueError("Expected two speakers")
    speakers: dict[int, str] = {}
    for entry in entries:
        record = json_io.object_map(entry)
        channel = record.get("channel")
        name = record.get("speaker_id")
        if (
            not isinstance(channel, int)
            or isinstance(channel, bool)
            or not isinstance(name, str | int)
            or isinstance(name, bool)
            or not str(name).strip()
        ):
            raise ValueError("Invalid channel or speaker ID")
        speakers[channel] = str(name).strip()
    if set(speakers) != {0, 1} or speakers[0] == speakers[1]:
        raise ValueError("Expected distinct speakers on channels 0 and 1")
    return speakers[0], speakers[1]


def _resample(stereo: Samples, rate: int) -> Samples:
    """Low-pass and decimate without advancing the causal FIR's delay."""
    if (
        rate != 48000
        or stereo.ndim != 2
        or stereo.shape[1] != 2
        or stereo.dtype != np.float32
        or not np.isfinite(stereo).all()
    ):
        raise ValueError("Expected finite 48 kHz stereo float32 audio")
    steps = (len(stereo) // 3 - _TAIL) // _STEP
    if steps < 1:
        raise ValueError("Recording shorter than one complete step")
    taps = signal.firwin(97, 7000, fs=rate, window=("kaiser", 7.0))
    pcm = signal.upfirdn(taps.astype(np.float32), stereo, down=3, axis=0)
    return np.asarray(pcm[: steps * _STEP + _TAIL], dtype=np.float32)


def _playing(channel: Samples) -> npt.NDArray[np.bool_]:
    """Detect sustained audio above a trailing floor in each 320 ms step."""
    frames = channel[:-_TAIL].reshape(-1, 16, 320)
    rms = np.sqrt(np.mean(frames**2, axis=-1))
    # Estimate the floor using quiet frames in the most recent 32 steps.
    quiet = np.partition(rms, 1, axis=1)[:, 1]
    history = np.lib.stride_tricks.sliding_window_view(
        np.pad(quiet, (31, 0), mode="edge"), 32
    )
    floor = np.partition(history, 3, axis=1)[:, 3]
    threshold = np.clip(floor * 3.16, 0.0025, 0.016)
    active = rms > threshold[:, None]
    return np.asarray((active[:, 1:] & active[:, :-1]).any(axis=1))


def _groups(pairs: dict[str, Speakers]) -> list[list[str]]:
    """Return whole connected components in the speaker co-occurrence graph."""
    by_speaker: dict[str, set[str]] = {}
    for session, pair in pairs.items():
        for speaker in pair:
            by_speaker.setdefault(speaker, set()).add(session)
    unseen = set(pairs)
    groups = []
    while unseen:
        pending = {min(unseen)}
        group = []
        while pending:
            current = pending.pop()
            unseen.remove(current)
            group.append(current)
            for speaker in pairs[current]:
                pending.update(by_speaker[speaker] & unseen)
        groups.append(sorted(group))
    return groups


def partition(pairs: dict[str, Speakers]) -> dict[str, str]:
    """Find the closest 80/10/10 session counts with intact speaker groups."""
    if len(pairs) < 3:
        raise ValueError("At least three conversations required")
    groups = _groups(pairs)
    if len(groups) < 3:
        # If connected speakers preclude 3 splits, still keep pairs together.
        by_pair: dict[tuple[str, ...], list[str]] = {}
        for session in sorted(pairs):
            by_pair.setdefault(tuple(sorted(pairs[session])), []).append(
                session
            )
        groups = list(by_pair.values())
        if len(groups) < 3:
            groups = [[session] for session in sorted(pairs)]
    # Retain a single deterministic allocation per reachable pair of counts.
    paths: dict[tuple[int, int], tuple[int, ...]] = {(0, 0): ()}
    for group in groups:
        next_paths: dict[tuple[int, int], tuple[int, ...]] = {}
        for (val, test), path in paths.items():
            for index, counts in enumerate(
                (
                    (val, test),
                    (val + len(group), test),
                    (val, test + len(group)),
                )
            ):
                next_paths.setdefault(counts, (*path, index))
        paths = next_paths
    size = len(pairs)
    candidates = (k for k in paths if min(k) > 0 and sum(k) < size)
    best = min(
        candidates,
        key=lambda k: sum((10 * n - size) ** 2 for n in k),
    )
    return {
        session: _SPLITS[index]
        for group, index in zip(groups, paths[best], strict=True)
        for session in group
    }


def _members(
    shards: Sequence[Path], suffix: str
) -> Iterator[tuple[str, bytes]]:
    """Read bounded regular members, skipping other payloads by tar offset."""
    seen: set[str] = set()
    limit = 512 << 20 if suffix == ".flac" else 16 << 20
    for shard in sorted(shards):
        with tarfile.open(shard, "r:") as archive:
            for member in archive:
                if not member.name.endswith(suffix):
                    continue
                path = files.relative_path(member.name.removeprefix("./"))
                session = path.stem
                if (
                    not member.isfile()
                    or not 0 < member.size <= limit
                    or not re.fullmatch(
                        r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", session
                    )
                    or session.endswith("--1")
                    or session in seen
                ):
                    raise ValueError(
                        f"Invalid or duplicate member: {member.name}"
                    )
                seen.add(session)
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError("Missing member data")
                with stream:
                    yield session, stream.read()


def _write(
    session: str,
    stereo: Samples,
    directory: Path,
    reverse: bool,
) -> dict[str, int]:
    """Keep both microphone perspectives in a single assigned split."""
    counts = {}
    directory.mkdir(parents=True, exist_ok=True)
    for microphone in range(2 if reverse else 1):
        name = session if microphone == 0 else session + "--1"
        playing = _playing(stereo[:, 1 - microphone])
        with (directory / f"{name}.npz").open("xb") as output:
            np.savez(output, pcm=stereo[:, microphone], playing=playing)
        counts[name] = int(playing.sum())
    return counts


def prepare(
    shards: Sequence[Path],
    raw: Path,
    decode: Decoder,
    *,
    reverse: bool = False,
    expected_sessions: int = 58,
) -> dict[str, object]:
    """Write a fresh raw cache with a manifest after all recordings pass."""
    pairs = {
        session: _speakers(data) for session, data in _members(shards, ".json")
    }
    if len(pairs) != expected_sessions:
        raise ValueError(
            f"Expected {expected_sessions} pairs, got {len(pairs)}"
        )
    assignment = partition(pairs)
    speakers: dict[str, set[str]] = {}
    for session, pair in pairs.items():
        for speaker in pair:
            speakers.setdefault(speaker, set()).add(assignment[session])
    if raw.exists() and any(raw.iterdir()):
        raise ValueError("Expected an empty raw cache directory")
    sessions: dict[str, object] = {}
    for session, payload in _members(shards, ".flac"):
        if session not in pairs:
            raise ValueError(f"Missing metadata: {session}")
        stereo = _resample(*decode(payload))
        split = assignment[session]
        sessions[session] = {
            "split": split,
            "speakers": pairs[session],
            "steps": (len(stereo) - _TAIL) // _STEP,
            "playing_steps": _write(session, stereo, raw / split, reverse),
        }
    if set(sessions) != set(pairs):
        raise ValueError("Missing audio for one or more sessions")
    manifest: dict[str, object] = {
        "sessions": sessions,
        "reverse": reverse,
        "split_counts": {
            split: list(assignment.values()).count(split) for split in _SPLITS
        },
        "shared_speakers": {
            name: sorted(splits)
            for name, splits in speakers.items()
            if len(splits) > 1
        },
    }
    (raw / "manifest.json").write_text(
        json_io.canonical(manifest), encoding="utf-8"
    )
    return manifest
