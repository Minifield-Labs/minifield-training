"""Replay training microphones with optional competing conversations."""

import hashlib
from pathlib import Path

import numpy as np
import numpy.typing as npt

from examples.turn_detection import audio_cache
from examples.turn_detection import corpus
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.artifacts import files

type Samples = corpus.Samples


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


def background_plan(names: list[str], seed: int) -> dict[str, str]:
    """Mix one perspective per pair with both voices of a different pair."""
    pairs = sorted(n for n in names if not n.endswith("--1.npz"))
    if len(pairs) < 2:
        raise ValueError("Background mixing needs two training conversations")
    rng = np.random.default_rng([seed, 1])
    rng.shuffle(pairs)
    return {
        name if rng.integers(2) else partner(name): pairs[i - 1]
        for i, name in enumerate(pairs)
    }


def _level(pcm: Samples) -> float:
    """Measure the 90th percentile of 20 ms frame RMS levels."""
    frames = pcm[:-240].reshape(-1, 320)
    power = np.einsum("ij,ij->i", frames, frames) / 320
    return float(np.sqrt(np.percentile(power, 90)))


def _mix(
    mic: Samples, logits: Samples, background: Samples, rng: np.random.Generator
) -> None:
    """Mix an excerpt and mark background speech in otherwise silent steps."""
    available = corpus.step_count(background.size)
    steps = min(len(logits), available)
    start = int(rng.integers(len(logits) - steps + 1))
    offset = int(rng.integers(available - steps + 1)) * 5120
    length = steps * 5120 + 240
    excerpt = background[offset : offset + length]
    level = _level(excerpt)
    reference = _level(mic)
    if min(reference, level) < 0.0025:
        return
    gain = reference / level * 10 ** (-rng.uniform(6, 24) / 20)
    excerpt *= np.float32(gain)
    ramp = np.linspace(0, 1, 160, dtype=np.float32)
    excerpt[:160] *= ramp
    excerpt[-160:] *= ramp[::-1]
    target = mic[start * 5120 : start * 5120 + length]
    target += excerpt
    np.clip(target, -1, 1, out=target)
    scores = logits[start : start + steps]
    silent = train_model.STATES.index("silent")
    other = train_model.STATES.index("third_party")
    mask = corpus.playback(excerpt) & (scores.argmax(axis=1) == silent)
    scores[mask, silent], scores[mask, other] = (
        scores[mask, other],
        scores[mask, silent],
    )


def _microphone(raw: Path, name: str) -> tuple[Samples, npt.NDArray[np.bool_]]:
    """Load one aligned recording from the training split."""
    with np.load(files.contained_file(raw, name)) as source:
        pcm: Samples = source["pcm"]
        playing: npt.NDArray[np.bool_] = source["playing"]
    if (
        pcm.dtype != np.float32
        or playing.ndim != 1
        or not playing.size
        or pcm.shape != (5120 * playing.size + 240,)
        or not np.isfinite(pcm).all()
    ):
        raise ValueError("Expected aligned 16 kHz mono PCM")
    return pcm, playing


def windows(
    root: Path,
    name: str,
    bank: npt.ArrayLike,
    seed: int,
    *,
    donor: str | None = None,
    labels: npt.NDArray[np.int32] | None = None,
) -> list[train_data.Window]:
    """Keep the original microphone's playback flags and foreground events."""
    other = partner(name)
    pair = min(name, other)
    key = hashlib.sha256(f"{seed}:{pair}".encode()).digest()
    raw = root / "raw/train"
    mic, playing = _microphone(raw, name)
    targets = files.contained_file(root / "teacher-labels/train", name)
    with np.load(targets) as teacher:
        logits = teacher["logits"]
    if donor is not None:
        if donor in (name, other):
            raise ValueError("Expected an unrelated conversation")
        background, _ = _microphone(raw, donor)
        background += _microphone(raw, partner(donor))[0]
        _mix(
            mic,
            logits,
            background,
            np.random.default_rng(int.from_bytes(key[1:])),
        )
        del background
    if (name == pair) == bool(key[0] & 1):
        rng = np.random.default_rng(int.from_bytes(key))
        simulate_room(mic, _microphone(raw, other)[0], rng)
    return train_data.windows(
        name,
        audio_cache.mels(mic, bank),
        playing,
        logits,
        labels if labels is not None else np.full(playing.size, -1, np.int32),
        steps=32,
        context=8,
        mode="full",
    )
