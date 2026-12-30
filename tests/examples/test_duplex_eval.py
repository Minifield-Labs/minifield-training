"""Synthetic acoustic control for the paired detector replay."""

import dataclasses
from pathlib import Path

import numpy as np

from examples.turn_detection import duplex_data
from examples.turn_detection import duplex_eval


def test_matched_echo() -> None:
    """Change neither the clean pairing nor the timing of speaker leakage."""
    case = duplex_data.Case(
        "v1.5", "background_speech", "a", Path("a"), False, (1.1, 1.2), 0.1, 2
    )
    donor = np.zeros(16000, np.float32)
    donor[0] = 1.0
    clip = np.zeros(32000, np.float32)
    clean = clip.copy()
    duplex_eval.playback(case, clip, donor)
    duplex_eval.playback(dataclasses.replace(case, clean=True), clean, donor)
    np.testing.assert_array_equal(clean, clip)
    assert 3 * 5120 + 480 <= np.flatnonzero(clip)[0] <= 3 * 5120 + 2400
