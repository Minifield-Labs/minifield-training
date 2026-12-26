"""Trace publication during evaluation retries."""

from pathlib import Path

import numpy as np
import pytest

from examples.turn_detection import evaluate
from examples.turn_detection import train_data


def test_interrupted_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partial NPZ bytes never replace a previously scored session."""
    evaluator = evaluate.Evaluator(
        lambda _base, _adapters, batch: batch["audio"][:, :, 0],
        {},
        train_data.batches(2, 4, 8),
        tmp_path,
        synthetic=True,
    )
    records = train_data.tiny(2)["validation"]
    evaluator.score(records, {}, "validation")
    trace = tmp_path / "validation.npz"
    with np.load(trace, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["offsets"], [0, 7])
        assert saved["student_logits"].shape == (7, 8)
    before = trace.read_bytes()

    def interrupt(path: Path, **_arrays: object) -> None:
        path.write_bytes(b"partial")
        raise OSError("Interrupted trace")

    monkeypatch.setattr(np, "savez", interrupt)
    with pytest.raises(OSError, match="Interrupted trace"):
        evaluator.score(records, {}, "validation")
    assert trace.read_bytes() == before
    assert set(tmp_path.iterdir()) == {trace, tmp_path / "validation.json"}
