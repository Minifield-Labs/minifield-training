"""Hand-count decisions at annotation boundaries and in paired controls."""

import dataclasses
from pathlib import Path

import pytest

from examples.turn_detection import duplex_data
from examples.turn_detection import duplex_score


def test_overlap() -> None:
    """Pair by sample and count only the first stop after onset for latency."""
    first = duplex_data.Case(
        "v1.5",
        "user_interruption",
        "a",
        Path("a"),
        False,
        (1.295, 1.935),
        0.1,
        2.56,
    )
    second = dataclasses.replace(first, sample="b")
    cases = [
        first,
        second,
        dataclasses.replace(second, clean=True),
        dataclasses.replace(first, clean=True),
    ]
    labels = [
        [0, 0, 7, 3, 4, 2, 3, 0],
        [0, 0, 0, 0, 3, 3, 0, 0],
        [0, 0, 0, 0, 0, 3, 0, 0],
        [0] * 8,
    ]
    assert duplex_score.score(cases, labels)[first.task] == {
        "n": 2,
        "stop": 2,
        "stop_before_end": 1,
        "stop_within_640ms": 1,
        "stop_within_960ms": 2,
        "early_stop": 1,
        "ack": 1,
        "third_party": 1,
        "confirmed_before_playback": 1,
        "clean_stop": 1,
        "new_stop": 1,
        "median_ms": 640,
        "p90_ms": 960,
    }
    with pytest.raises(ValueError, match="clean control"):
        duplex_score.score(cases[:-1], labels[:-1])


def test_pause_and_backchannel() -> None:
    """Separate pauses without ticks and ignore replies in the final second."""
    pause = duplex_data.Case(
        "v1.0",
        "synthetic_pause_handling",
        "a",
        Path("a"),
        False,
        (0.4, 0.5),
        None,
        2.56,
    )
    cases = [
        pause,
        dataclasses.replace(pause, sample="b", event=(0.335, 1.335)),
        dataclasses.replace(pause, task="icc_backchannel", event=None),
    ]
    labels = [[7] * 8, [7, 5, 7, 0, 0, 0, 0, 0], [0] * 4 + [7] * 4]
    assert duplex_score.score(cases, labels) == {
        pause.task: {
            "n": 2,
            "confirmed_in_pause": 1,
            "draft_in_pause": 1,
            "no_decision_tick": 1,
            "pause_0s": [0, 1],
            "pause_1s": [1, 1],
            "pause_2s": [0, 0],
        },
        "icc_backchannel": {"n": 1, "confirmed_before_last_second": 0},
    }
