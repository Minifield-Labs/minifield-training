"""Prove that staged comparisons resume without advancing the test set."""

from pathlib import Path
import subprocess
from unittest import mock

import pytest

from examples.turn_detection import series


def capture_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, ...]]:
    """Record child arguments and simulate publication after training."""
    calls: list[tuple[str, ...]] = []

    def capture(*args: str | Path) -> None:
        command = tuple(map(str, args))
        calls.append(command)
        if command[0] == "upper_cache" and "--evaluation-only" not in command:
            for mode in ("upper", "full"):
                dest = tmp_path / "datasets" / mode
                dest.mkdir(parents=True)
                (dest / "manifest.json").touch()
        elif command[0] == "train" and "--max-steps" not in command:
            root = Path(command[command.index("--output") + 1])
            if "full" not in command:
                (root / "adapter").mkdir(parents=True, exist_ok=True)
                (root / "adapter/model.safetensors").touch()
                (root / "adapter/config.json").write_bytes(b'{"step": 8}')
                (root / "events.jsonl").write_bytes(
                    b'{"epoch_size": 4.0}\n{"selected_step": 8.0}\n'
                )
            else:
                root.mkdir(parents=True, exist_ok=True)
                (root / "selected.json").touch()

    monkeypatch.setattr(series, "invoke", capture)
    return calls


def test_sequence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the first process for a new run stops at update two."""
    calls = capture_runs(tmp_path, monkeypatch)
    series.extend(tmp_path)
    assert len(calls) == 5 and calls[0][0] == "upper_cache"
    assert (
        "--evaluation-only" not in calls[0] and "--train-only" not in calls[0]
    )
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
    step = series.paths(tmp_path)["E"] / "checkpoints/step-00000002"
    step.mkdir(parents=True)
    series.extend(tmp_path)
    assert len(calls) == 2 and "--max-steps" in calls[0]
    calls.clear()
    (series.paths(tmp_path)["E"] / "selected.json").unlink()
    (step / "manifest.json").touch()
    series.extend(tmp_path, platform="gpu")
    assert calls[0][calls[0].index("--platform") + 1] == "gpu"
    assert len(calls) == 1 and "--max-steps" not in calls[0]


def test_default_and_invalid_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ordinary launches synchronous and reject invalid cutoffs early."""
    monkeypatch.delenv("TURN_MAX_RSS_GIB", raising=False)
    with (
        mock.patch.object(subprocess, "run") as run,
        mock.patch.object(subprocess, "Popen") as launch,
    ):
        series.invoke("train")
        run.assert_called_once_with(mock.ANY, check=True)
        for value in ("bad", "inf", "nan", "0", "-1"):
            monkeypatch.setenv("TURN_MAX_RSS_GIB", value)
            with pytest.raises(ValueError, match="TURN_MAX_RSS_GIB"):
                series.invoke("train")
        launch.assert_not_called()


@pytest.mark.parametrize("stubborn", [False, True])
def test_child_cutoff(monkeypatch: pytest.MonkeyPatch, stubborn: bool) -> None:
    """Ignore virtual memory, allow equality and escalate only on timeout."""
    monkeypatch.setenv("TURN_MAX_RSS_GIB", "1")
    timeout = subprocess.TimeoutExpired("train", 1)
    with (
        mock.patch.object(subprocess, "Popen") as launch,
        mock.patch.object(Path, "read_text", autospec=True) as read,
    ):
        read.side_effect = [
            "VmSize: 9999999 kB\nVmRSS:\t1048576 kB\n",
            "VmRSS: 1572864 kB\n",
        ]
        child = launch.return_value.__enter__.return_value
        child.pid = 433
        child.poll.return_value = None
        child.wait.side_effect = [
            timeout,
            timeout,
            timeout if stubborn else -15,
            -9,
        ]
        with pytest.raises(MemoryError, match="train PID 433 host RSS 1.500"):
            series.invoke("train")
        assert [c.args[0] for c in read.call_args_list] == [
            Path("/proc/433/status")
        ] * 2
        child.terminate.assert_called_once_with()
        assert child.kill.call_count == int(stubborn)
        waits = [mock.call(timeout=1)] * 2 + [mock.call(timeout=5)]
        if stubborn:
            waits.append(mock.call())
        assert child.wait.call_args_list == waits


def test_exit_during_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve a failed child's exit code if its proc entry vanishes."""
    monkeypatch.setenv("TURN_MAX_RSS_GIB", "35")
    with (
        mock.patch.object(subprocess, "Popen") as launch,
        mock.patch.object(Path, "read_text", side_effect=FileNotFoundError),
    ):
        child = launch.return_value.__enter__.return_value
        child.poll.side_effect = [None, 7, 7]
        child.wait.side_effect = subprocess.TimeoutExpired("train", 1)
        child.returncode = 7
        with pytest.raises(subprocess.CalledProcessError) as error:
            series.invoke("train")
        assert error.value.returncode == 7
        child.terminate.assert_not_called()
        child.kill.assert_not_called()


@pytest.mark.parametrize("code", [0, 7])
def test_missing_rss_during_teardown(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """Linux can release the address space before waitpid sees the exit."""
    monkeypatch.setenv("TURN_MAX_RSS_GIB", "35")
    with (
        mock.patch.object(subprocess, "Popen") as launch,
        mock.patch.object(Path, "read_text", return_value="State: R"),
    ):
        child = launch.return_value.__enter__.return_value
        child.poll.side_effect = [None, None, code]
        child.wait.side_effect = [subprocess.TimeoutExpired("train", 1), code]
        child.returncode = code
        if code:
            with pytest.raises(subprocess.CalledProcessError) as error:
                series.invoke("train")
            assert error.value.returncode == code
        else:
            series.invoke("train")
        child.wait.assert_called_with(timeout=5)
        child.terminate.assert_not_called()
        child.kill.assert_not_called()


def test_missing_rss_persists(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop an unmonitorable child after one bounded grace period."""
    monkeypatch.setenv("TURN_MAX_RSS_GIB", "35")
    timeout = subprocess.TimeoutExpired("train", 1)
    with (
        mock.patch.object(subprocess, "Popen") as launch,
        mock.patch.object(Path, "read_text", return_value="State: R") as read,
    ):
        child = launch.return_value.__enter__.return_value
        child.pid = 433
        child.poll.return_value = None
        child.wait.side_effect = [timeout, timeout, -15]
        with pytest.raises(RuntimeError, match="Missing VmRSS for PID 433"):
            series.invoke("train")
        assert read.call_count == 2
        child.terminate.assert_called_once_with()
        child.kill.assert_not_called()
