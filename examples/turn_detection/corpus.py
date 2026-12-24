"""Prepare clean, channel-separated otoSpeech sessions without extraction."""

from collections.abc import Callable, Iterator, Sequence
import json
from pathlib import Path
import re
import tarfile
import tempfile

import numpy as np
import numpy.typing as npt
from scipy import optimize  # type: ignore[import-untyped]
from scipy import signal

from minifield_training.artifacts import files
from minifield_training.core import json_io

type Samples = npt.NDArray[np.float32]
type Decoder = Callable[[bytes], tuple[Samples, int]]
type Speakers = tuple[str, str]
_STEP = 5120
_TAIL = 240
_SPLITS = ("train", "validation", "test")


def speaker_ids(data: bytes) -> Speakers:
    """Read the two distinct channel IDs without retaining profile fields."""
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


def resample(stereo: Samples, rate: int) -> Samples:
    """Low-pass and decimate without advancing the causal FIR's delay."""
    if (
        rate not in (48000, 44100)
        or stereo.ndim != 2
        or stereo.shape[1] != 2
        or stereo.dtype != np.float32
        or not np.isfinite(stereo).all()
    ):
        raise ValueError("Expected finite 44.1 or 48 kHz stereo float32 audio")
    up, down = (1, 3) if rate == 48000 else (160, 441)
    steps = (len(stereo) * up // down - _TAIL) // _STEP
    if steps < 1:
        raise ValueError("Recording shorter than one complete step")
    # 1 ms group delay at either source rate. Keep the full causal delay.
    fs = rate * up
    taps = up * signal.firwin(
        2 * (fs // 1000) + 1, 7000, fs=fs, window=("kaiser", 7.0)
    )
    pcm = signal.upfirdn(
        taps.astype(np.float32), stereo, up=up, down=down, axis=0
    )
    return np.asarray(pcm[: steps * _STEP + _TAIL], dtype=np.float32)


def playback(channel: Samples) -> npt.NDArray[np.bool_]:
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


def _by_microphone(pairs: dict[str, Speakers]) -> dict[str, str]:
    """Keep microphone identities disjoint and minimize cross-role overlap."""
    grouped: dict[str, list[str]] = {}
    for session in sorted(pairs):
        grouped.setdefault(pairs[session][0], []).append(session)
    groups = list(grouped.values())
    count = len(groups)
    if count < 3:
        raise ValueError("Need at least three distinct microphone speakers")

    # Charge a split for every speaker and unordered pair it uses. Only
    # identities spanning multiple mic groups can affect that objective.
    linked: dict[tuple[str, ...], set[int]] = {}
    for index, group in enumerate(groups):
        for session in group:
            left, right = pairs[session]
            for key in ((left,), (right,), tuple(sorted((left, right)))):
                linked.setdefault(key, set()).add(index)
    shared = [members for members in linked.values() if len(members) > 1]
    # One binary assignment per mic and split, then presence indicators
    # for shared identities and two absolute errors in holdout size.
    size = 3 * (count + len(shared)) + 2
    basis = np.eye(size)
    variables = basis[:-2].reshape(-1, 3, size)
    mic = variables[:count]
    sizes = np.asarray([len(group) for group in groups])
    holdout = np.einsum("i,ijk->jk", sizes, mic[:, 1:])
    target = len(pairs) / 10
    constraints = [
        optimize.LinearConstraint(mic.sum(1), 1, 1),
        optimize.LinearConstraint(mic.sum(0), min(3, count // 3), np.inf),
        optimize.LinearConstraint(holdout - basis[-2:], -np.inf, target),
        optimize.LinearConstraint(holdout + basis[-2:], target, np.inf),
    ]
    for presence, group_ids in zip(variables[count:], shared, strict=True):
        for index in sorted(group_ids):
            constraints.append(
                optimize.LinearConstraint(mic[index] - presence, -np.inf, 0)
            )

    # A tenth of a conversation outweighs every possible overlap saving.
    cost = np.ones(size)
    cost[: 3 * count] = 0
    cost[-2:] = 10 * (2 * len(shared) + 1)
    solution = optimize.milp(
        cost,
        integrality=np.arange(size) < 3 * count,
        constraints=constraints,
        options={"mip_rel_gap": 0.0},
    )
    if not solution.success:
        raise ValueError("Could not partition microphone speakers")
    chosen = solution.x[: 3 * count].reshape(count, 3).argmax(1)
    return {
        session: _SPLITS[int(split)]
        for group, split in zip(groups, chosen, strict=True)
        for session in group
    }


def partition(
    pairs: dict[str, Speakers], *, reverse: bool = False
) -> dict[str, str]:
    """Find the closest 80/10/10 session counts with intact speaker groups."""
    if len(pairs) < 3:
        raise ValueError("At least three conversations required")
    groups = _groups(pairs)
    if len(groups) < 3:
        if not reverse:
            return _by_microphone(pairs)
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


def _valid_session(session: str) -> bool:
    return re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", session
    ) is not None and not session.endswith("--1")


def members(shards: Sequence[Path], suffix: str) -> Iterator[tuple[str, bytes]]:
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
                    or not _valid_session(session)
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


def write_channels(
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
        playing = playback(stereo[:, 1 - microphone])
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
        session: speaker_ids(data) for session, data in members(shards, ".json")
    }
    if len(pairs) != expected_sessions:
        raise ValueError(
            f"Expected {expected_sessions} pairs, got {len(pairs)}"
        )
    assignment = partition(pairs, reverse=reverse)
    if raw.exists() and any(raw.iterdir()):
        raise ValueError("Expected an empty raw cache directory")
    sessions: dict[str, dict[str, object]] = {}
    for session, payload in members(shards, ".flac"):
        if session not in pairs:
            raise ValueError(f"Missing metadata: {session}")
        stereo = resample(*decode(payload))
        split = assignment[session]
        sessions[session] = {
            "split": split,
            "speakers": pairs[session],
            "steps": (len(stereo) - _TAIL) // _STEP,
            "playing_steps": write_channels(
                session, stereo, raw / split, reverse
            ),
        }
    if set(sessions) != set(pairs):
        raise ValueError("Missing audio for one or more sessions")
    return _publish(raw, sessions, pairs, assignment, reverse)


def _publish(
    raw: Path,
    sessions: dict[str, dict[str, object]],
    pairs: dict[str, Speakers],
    assignment: dict[str, str],
    reverse: bool,
) -> dict[str, object]:
    """Expose microphone leakage separately from playback-only overlap."""
    speakers: dict[str, set[str]] = {}
    microphones: dict[str, set[str]] = {}
    pair_splits: dict[tuple[str, ...], set[str]] = {}
    for session, pair in pairs.items():
        split = assignment[session]
        pair_splits.setdefault(tuple(sorted(pair)), set()).add(split)
        for speaker in pair:
            speakers.setdefault(speaker, set()).add(split)
        for name in (pair if reverse else pair[:1]):
            microphones.setdefault(name, set()).add(split)
    manifest: dict[str, object] = {
        "sessions": sessions,
        "reverse": reverse,
        "split_counts": {
            split: list(assignment.values()).count(split) for split in _SPLITS
        },
        "microphone_counts": {
            split: sum(split in values for values in microphones.values())
            for split in _SPLITS
        },
        "shared_microphones": {
            name: sorted(splits)
            for name, splits in microphones.items()
            if len(splits) > 1
        },
        "shared_speakers": {
            name: sorted(splits)
            for name, splits in speakers.items()
            if len(splits) > 1
        },
        "shared_pairs": [
            {"speakers": pair, "splits": sorted(splits)}
            for pair, splits in sorted(pair_splits.items())
            if len(splits) > 1
        ],
    }
    (raw / "manifest.json").write_text(
        json_io.canonical(manifest), encoding="utf-8"
    )
    return manifest


def repartition(raw: Path, destination: Path) -> dict[str, object]:
    """Hardlink recordings into a new tree on the same device."""
    if destination.exists() or destination.resolve().is_relative_to(
        raw.resolve()
    ):
        raise ValueError("Expected a new destination outside the raw tree")
    path = files.contained_file(raw, "manifest.json")
    manifest = json_io.object_map(json.loads(path.read_text(encoding="utf-8")))
    reverse = manifest.get("reverse")
    if not isinstance(reverse, bool):
        raise ValueError("Missing perspective setting")
    records = json_io.object_map(manifest["sessions"])
    sessions = {key: json_io.object_map(v) for key, v in records.items()}
    pairs: dict[str, Speakers] = {}
    sources: dict[str, list[Path]] = {}
    for session, record in sessions.items():
        pair = record["speakers"]
        split = record["split"]
        if (
            not _valid_session(session)
            or split not in _SPLITS
            or not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(s, str) and s.strip() for s in pair)
            or pair[0] == pair[1]
        ):
            raise ValueError("Invalid raw session metadata")
        pairs[session] = (pair[0], pair[1])
        names = [session, session + "--1"] if reverse else [session]
        if set(json_io.object_map(record["playing_steps"])) != set(names):
            raise ValueError("Invalid raw perspectives")
        sources[session] = [
            files.contained_file(raw, f"{split}/{name}.npz") for name in names
        ]
    assignment = partition(pairs, reverse=reverse)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        staged = Path(scratch) / "raw"
        for session, split in assignment.items():
            sessions[session]["split"] = split
            directory = staged / split
            directory.mkdir(parents=True, exist_ok=True)
            for source in sources[session]:
                (directory / source.name).hardlink_to(source)
        result = _publish(staged, sessions, pairs, assignment, reverse)
        staged.rename(destination)
    return result
