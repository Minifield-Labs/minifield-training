"""Fail closed before loading any checkpoint-provided Python."""

from pathlib import Path

import pytest

from examples.turn_detection import verify


def test_unverified_snapshot_fails_before_weight_access(tmp_path: Path) -> None:
    """Unpinned modeling code never reaches the model loader."""
    source = tmp_path / "model"
    source.mkdir()
    (source / "extra.py").write_text("raise AssertionError", encoding="utf-8")
    with pytest.raises(ValueError, match="Unverified"):
        verify.stage_reference(source, tmp_path / "stage")
