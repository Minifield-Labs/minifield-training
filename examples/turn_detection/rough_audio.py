"""Replay one clean and one simulated room microphone per training pair."""

import hashlib
from pathlib import Path

import numpy as np
import numpy.typing as npt

from examples.turn_detection import audio_cache
from examples.turn_detection import train_data
from minifield_training.artifacts import files

type Samples = npt.NDArray[np.float32]


def partner(name: str) -> str:
    """Return the opposite microphone in a paired training recording."""
    if Path(name).name != name or Path(name).suffix != ".npz":
        raise ValueError("Expected a training NPZ basename")
    if name.endswith("--1.npz"):
        return name.removesuffix("--1.npz") + ".npz"
    return Path(name).stem + "--1.npz"


def simulate_room(
    mic: Samples, playback: Samples, rng: np.random.Generator
) -> None:
    """Add causal speaker leakage, early reflections and microphone rolloff."""
    if playback.shape != mic.shape or playback.dtype != np.float32:
        raise ValueError("Mismatched playback samples")
    delay = int(rng.integers(480, 2401))
    mic[delay:] += np.float32(rng.uniform(0.06, 0.24)) * playback[:-delay]
    direct = mic.copy()
    for start, gain in ((112, 0.13), (304, -0.08), (736, 0.05), (1536, 0.03)):
        lag = int(rng.integers(start, start * 2))
        mic[lag:] += np.float32(gain) * direct[:-lag]
    blend = np.float32(rng.uniform(0.2, 0.4))
    direct[:] = mic
    mic *= 1 - blend
    mic[1:] += blend * direct[:-1]
    np.clip(mic, -1, 1, out=mic)


def windows(
    root: Path, name: str, bank: npt.ArrayLike, seed: int
) -> list[train_data.Window]:
    """Keep the clean playback flags and supervision for both perspectives."""
    other = partner(name)
    pair = min(name, other)
    key = hashlib.sha256(f"{seed}:{pair}".encode()).digest()
    raw = root / "raw/train"
    with np.load(files.contained_file(raw, name)) as source:
        mic, playing = source["pcm"], source["playing"]
    if mic.dtype != np.float32 or mic.shape != (5120 * playing.size + 240,):
        raise ValueError("Expected aligned 16 kHz mono PCM")
    if (name == pair) == bool(key[0] & 1):
        rng = np.random.default_rng(int.from_bytes(key))
        with np.load(files.contained_file(raw, other)) as second:
            simulate_room(mic, second["pcm"], rng)
    targets = files.contained_file(root / "teacher-labels/train", name)
    with np.load(targets) as teacher:
        return train_data.windows(
            name,
            audio_cache.mels(mic, bank),
            playing,
            teacher["logits"],
            np.full(playing.size, -1, np.int32),
            steps=32,
            context=8,
            mode="full",
        )
