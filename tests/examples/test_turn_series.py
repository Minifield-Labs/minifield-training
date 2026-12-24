"""Prove that staged comparisons resume without advancing the test set."""

from pathlib import Path

import pytest

from examples.turn_detection import series


def test_sequence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the first process for a new run stops at update two."""
    calls: list[tuple[str, ...]] = []

    def capture(*args: str | Path) -> None:
        command = tuple(map(str, args))
        calls.append(command)
        if command[0] == "upper_cache":
            for mode in ("upper", "full"):
                dest = tmp_path / "datasets" / mode
                dest.mkdir(parents=True)
                (dest / "manifest.json").touch()
        elif "--max-steps" not in command:
            root = Path(command[command.index("--output") + 1])
            name = (
                "adapter/model.safetensors"
                if "upper" in command
                else "selected.json"
            )
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    monkeypatch.setattr(series, "invoke", capture)
    series.extend(tmp_path)
    assert len(calls) == 5 and calls[0][0] == "upper_cache"
    assert all("--test" not in c for c in calls)
    assert all(c[c.index("--platform") + 1] == "tpu" for c in calls[1:])
    for i, mode in ((1, "upper"), (3, "full")):
        assert mode in calls[i]
        assert calls[i][-3:] == ("--trace-phases", "--max-steps", "2")
        assert calls[i][:-3] == calls[i + 1]
    calls.clear()
    series.extend(tmp_path)
    assert not calls
    (series.paths(tmp_path)["E"] / "selected.json").unlink()
    (series.paths(tmp_path)["E"] / "checkpoints/step-00000002").mkdir(
        parents=True
    )
    series.extend(tmp_path, platform="gpu")
    assert calls[0][calls[0].index("--platform") + 1] == "gpu"
    assert len(calls) == 1 and "--max-steps" not in calls[0]
