"""Check rare-window sampling against explicit training timelines."""

import numpy as np
import pytest

from examples.turn_detection import exposure
from examples.turn_detection import train_data


def _windows(codes: list[int]) -> list[train_data.Window]:
    n = len(codes)
    return train_data.windows(
        "train",
        np.zeros((n, 4, 8), np.float32),
        np.arange(n) % 2 == 0,
        np.eye(8, dtype=np.float32)[codes],
        np.full(n, 3, np.int32),
        steps=2,
        context=1,
    )


def test_balanced_draws_and_no_reused_intervals() -> None:
    """Balance classes, skip a context-only event and keep original masks."""
    source = _windows([2, 2, 0, 0, 3, 2, 4, 0, 6, 0, 2, 0, 2, 0, 2, 0])
    result, report = exposure.select(source, 0.5, 43)
    assert len(result) == 12
    assert all(a is b for a, b in zip(result[:8], source, strict=True))
    assert len({w.id for w in result}) == 12
    assert [w.id for w in result[8:11]] == [
        "train:4:rare",
        "train:6:rare",
        "train:8:rare",
    ]
    assert "train:2:rare" not in {w.id for w in result}
    assert report == exposure.select(source, 0.5, 43)[1]
    assert report["before"] == {
        "silent": 7,
        "speaking": 0,
        "third_party": 6,
        "take_turn": 1,
        "acknowledge": 1,
        "eager_end": 0,
        "resumed": 1,
        "confirmed_end": 0,
    }
    for row in result[8:]:
        original = next(w for w in source if row.id == w.id + ":rare")
        assert row.context == original.context
        assert row.audio is original.audio
        assert row.logits is original.logits
        assert row.input_ids == original.input_ids
        assert row.labels is original.labels
    complete, summary = exposure.select(source, 1.0, 43)
    assert len(complete) == 15
    assert summary["extra_windows"] == 7
    assert summary["after"] == {
        "silent": 12,
        "speaking": 0,
        "third_party": 12,
        "take_turn": 2,
        "acknowledge": 2,
        "eager_end": 0,
        "resumed": 2,
        "confirmed_end": 0,
    }


def test_no_draw_from_human_labels_or_empty_request() -> None:
    """Reject silent no-ops, including a teacher with no scored rare states."""
    source = _windows([0, 1, 5, 7])
    with pytest.raises(ValueError, match="No scored"):
        exposure.select(source, 0.5, 43)
    with pytest.raises(ValueError, match="rounds to zero"):
        exposure.select(source, 0.1, 43)
