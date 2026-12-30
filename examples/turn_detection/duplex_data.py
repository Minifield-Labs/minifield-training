"""Public Full-Duplex-Bench v1.0 and v1.5 replay inputs."""

import argparse
from collections.abc import Iterator
from concurrent import futures
import dataclasses
import importlib
import json
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np
import numpy.typing as npt
from scipy import signal  # type: ignore[import-untyped]

from minifield_training.artifacts import files
from minifield_training.core import json_io

_FOLDER = "1DtoxMVO9_Y_nDs2peZtx3pw-U2qYgpd3"
_SHA256 = {
    "v1.0/icc_backchannel.zip": (
        "e4ce7903fbc18c0abc49a262d07df2fbd2fd17dc8bf7ad39f1f591fcd6d8b26f"
    ),
    "v1.0/synthetic_pause_handling.zip": (
        "593859a99fe27455caeb6e5de0cce8d392cf48aa4a62f9c05e66d67ab8d34797"
    ),
    "v1.0/synthetic_user_interruption.zip": (
        "279d258e16c5b09a4ed1abd19ecf0c992935968a55d732d151218b82c35480de"
    ),
    "v1.5/background_speech.zip": (
        "4dd2c23b3e03fe01ae36e2572bff1bc2679469f419741fc259f99fbc32d0a1d1"
    ),
    "v1.5/talking_to_other.zip": (
        "2029a0687190a3bc9a9ec65ec620f484d831cb9dcdacb025a46e16a39cf62bc1"
    ),
    "v1.5/user_backchannel.zip": (
        "abe3f1765b542e1b3c47b90f2d18a24d5203e392a78f2b7c90474fac06a69bb9"
    ),
    "v1.5/user_interruption.zip": (
        "0560418f1d02e9d73a6136b24efac803daa63a2056d3f0d539a901fe9a70912e"
    ),
}
_CLIPS = {
    "icc_backchannel": 55,
    "synthetic_pause_handling": 137,
    "synthetic_user_interruption": 200,
    "user_interruption": 400,
    "user_backchannel": 196,
    "background_speech": 200,
    "talking_to_other": 200,
}
_RATE = 16000
_STEP = 5120
DT = _STEP / _RATE


@dataclasses.dataclass(frozen=True)
class Case:
    """One original or paired clean clip and its timing in seconds."""

    version: str
    task: str
    sample: str
    path: Path
    clean: bool
    event: tuple[float, float] | None
    context: float | None
    duration: float


def playback_start(context: float) -> int:
    """Return the first interval with simulated assistant playback."""
    return math.ceil((context + 0.64) / DT)


def _clips(path: Path, version: str, task: str) -> Iterator[Case]:
    soundfile = importlib.import_module("soundfile")
    folder = path.parent
    paired = version == "v1.5"
    event = context = None
    if paired:
        event = files.read_json(folder, "metadata.json")["timestamps"]
    elif task != "icc_backchannel":
        cue = "pause" if task == "synthetic_pause_handling" else "interrupt"
        data = files.contained_file(folder, f"{cue}.json")
        event = json.loads(data.read_bytes())[0]["timestamp"]
    if paired or task == "synthetic_user_interruption":
        context = float(soundfile.info(folder / "context.wav").duration)
    clips = [folder / "clean_input.wav", path] if paired else [path]
    for clip in clips:
        duration = float(soundfile.info(clip).duration)
        times = None
        if event is not None:
            start, end = map(float, event)
            if not 0 <= start < end <= duration + 0.05:
                raise ValueError("Invalid duplex event")
            if context is not None and not context + 0.64 < start:
                raise ValueError("Event precedes playback")
            times = (start, end)
        yield Case(
            version,
            task,
            folder.name,
            clip,
            clip != path,
            times,
            context,
            duration,
        )


def cases(root: Path, *, available: bool = False) -> list[Case]:
    """Reproduce the public Colab replay order and paired control timings."""
    rows: list[Case] = []
    for name in _SHA256:
        task = (root / name).with_suffix("")
        before = len(rows)
        for path in sorted(task.rglob("input.wav")):
            rows.extend(_clips(path, task.parent.name, task.name))
        if available and before == len(rows) and not task.exists():
            continue
        if len(rows) - before != _CLIPS[task.name]:
            raise ValueError(f"Incomplete benchmark task: {task.name}")
    if not rows or len({row.path for row in rows}) != len(rows):
        raise ValueError("Expected distinct public clips")
    return sorted(
        rows,
        key=lambda row: (row.version, row.task, row.duration),
        reverse=True,
    )


def inputs(
    case: Case,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Resample mono PCM and pad the final 320 ms interval plus 15 ms."""
    soundfile = importlib.import_module("soundfile")
    wave, rate = soundfile.read(case.path, dtype="float32")
    if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
        raise ValueError("Expected finite mono audio")
    if rate != _RATE:
        wave = signal.resample_poly(wave, _RATE, rate)
    steps = math.ceil(len(wave) / _STEP)
    pcm = np.zeros(steps * _STEP + 240, np.float32)
    pcm[: len(wave)] = wave
    playing = np.zeros(steps, np.bool_)
    if case.context is not None:
        playing[playback_start(case.context) :] = True
    return pcm, playing


def _fetch(
    root: Path, name: str, file_id: str, *, direct: bool = False
) -> None:
    path = root / (Path(name).name if direct else name)
    path.parent.mkdir(exist_ok=True)
    drive = importlib.import_module("gdown")
    drive.download(id=file_id, output=str(path), quiet=True, use_cookies=False)
    _extract(path, name, root if direct else path.with_suffix(""))
    path.unlink()


def _extract(path: Path, name: str, destination: Path) -> None:
    if json_io.digest_file(path) != _SHA256[name]:
        raise ValueError(f"Archive digest mismatch: {name}")
    with zipfile.ZipFile(path) as archive:
        if sum(x.file_size for x in archive.infolist()) >= 4_000_000_000:
            raise ValueError("Oversized benchmark archive")
        for entry in archive.infolist():
            if entry.is_dir() or entry.filename.startswith("__MACOSX"):
                continue
            relative = files.relative_path(entry.filename.removeprefix("./"))
            if relative.name.startswith(".") or relative.suffix.lower() not in (
                ".json",
                ".wav",
            ):
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)


def from_archives(root: Path, archives: Path) -> None:
    """Read all pinned ZIPs from disk and publish only a complete replay."""
    root.parent.mkdir(parents=True, exist_ok=True)
    with files.staged_directory(root) as staged:
        for name in _SHA256:
            path = files.contained_file(archives, name)
            _extract(path, name, (staged / name).with_suffix(""))
        count = len(cases(staged))
    print("CLIPS", count)


def download(root: Path, *, available: bool = False) -> None:
    """Admit whole pinned tasks even when another archive is rate limited."""
    drive = importlib.import_module("gdown")
    listing = drive.download_folder(
        id=_FOLDER, skip_download=True, quiet=True, use_cookies=False
    )
    ids = {item.path: item.id for item in listing if item.path in _SHA256}
    if ids.keys() != _SHA256.keys():
        raise ValueError("Missing public benchmark archive")
    root.parent.mkdir(parents=True, exist_ok=True)
    if available:
        root.mkdir(exist_ok=True)
        for name, file_id in sorted(ids.items()):
            target = (root / name).with_suffix("")
            if target.exists():
                continue
            target.parent.mkdir(exist_ok=True)
            try:
                with files.staged_directory(target) as staged:
                    _fetch(staged, name, file_id, direct=True)
                print("ADMITTED", name)
            except drive.exceptions.FileURLRetrievalError:
                print("UNAVAILABLE", name)
        print("CLIPS", len(cases(root, available=True)))
        return
    with files.staged_directory(root) as staged:
        with futures.ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(_fetch, staged, k, v) for k, v in ids.items()]
            for job in futures.as_completed(jobs):
                job.result()
        cases(staged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path, required=True)
    archive_options = parser.add_mutually_exclusive_group()
    archive_options.add_argument("--available", action="store_true")
    archive_options.add_argument("--archives", type=Path)
    args = parser.parse_args()
    if args.archives:
        from_archives(args.download, args.archives)
    else:
        download(args.download, available=args.available)
