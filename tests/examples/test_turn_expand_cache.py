"""Exercise expansion orchestration using synthetic signatures and labels."""

import json
from pathlib import Path

import numpy as np
import pytest

from examples.turn_detection import expand_cache
from examples.turn_detection import expansion
from examples.turn_detection import series
from minifield_training.artifacts import files
from minifield_training.core import json_io

_PIN = "a" * 64
_RUNTIME = "b" * 64


def _original(root: Path) -> None:
    root.mkdir()
    (root / "teacher-manifest.sha256").write_text(_PIN, encoding="utf-8")
    labels = root / "teacher-labels"
    (labels / "train").mkdir(parents=True)
    key = "train/original.npz"
    pin = json_io.canonical([_PIN, _RUNTIME, "tpu-v1"])
    identity = json_io.canonical(["turn-v1", key, "c" * 64, pin, 2])
    np.savez(labels / key, identity=identity)
    files.write_json(
        labels / "manifest.json", {key: json_io.digest_file(labels / key)}
    )


def test_expand_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Keep every writing phase local to the training expansion or scratch."""
    root = tmp_path / "mounted"
    output = tmp_path / "combined"
    extra = root / "datasets/expansion"
    labels = extra / "teacher-labels"
    _original(root)
    monkeypatch.setattr(expansion, "verify", lambda path: {"steps": 2})
    calls: list[str] = []

    def invoke(name: str, *args: str | Path) -> None:
        if name == "combine":
            assert args == ("--root", root, "--output", output)
            calls.append(name)
            return
        assert "--train-only" in args and "--evaluation-only" not in args
        assert "--use-onsets" not in args
        assert args[args.index("--raw") + 1] == extra / "raw"
        dest = "upper"
        if name == "prepare":
            assert args[args.index("--targets") + 1] == labels
            assert args[args.index("--manifest-sha256") + 1] == _PIN
            assert args[args.index("--runtime-sha256") + 1] == _RUNTIME
            dest = "teacher-labels" if args[0] == "teacher" else "features"
        else:
            assert name == "upper_cache"
            assert args[args.index("--upper") + 1] == extra / "upper"
            assert args[args.index("--full") + 1] == extra / "full"
            (extra / "full").mkdir(exist_ok=True)
            files.write_json(extra / "full/manifest.json", {})
        calls.append(dest)
        if dest == "teacher-labels":
            assert (
                args[args.index("--runtime") + 1]
                == root / f"models/tpu_teacher-{_RUNTIME[:12]}.zip"
            )
            assert args[args.index("--model") + 1] == root / "models/teacher"
            (labels / "train").mkdir(parents=True, exist_ok=True)
            files.write_json(labels / "parity.json", {})
            np.savez(
                labels / "train/new.npz",
                logits=np.eye(8)[[3, 4]],
                decoded=np.array([4, 4]),
            )
        else:
            assert args[args.index("--model") + 1] == root / "models/d1-omni"
            assert args[args.index("--features") + 1] == extra / "features"
        (extra / dest).mkdir(exist_ok=True)
        files.write_json(extra / dest / "manifest.json", {})

    monkeypatch.setattr(series, "invoke", invoke)
    expand_cache.stage(root, _RUNTIME, output)
    assert calls == ["teacher-labels", "features", "upper", "combine"]
    captured = capsys.readouterr().out
    assert "argmax [0, 0, 0, 1, 1, 0, 0, 0]" in captured
    assert "decoded [0, 0, 0, 0, 2, 0, 0, 0]" in captured
    calls.clear()
    expand_cache.stage(root, _RUNTIME, output)
    assert calls == ["combine"]
    for missing, expected in (
        ("full/manifest.json", "upper"),
        ("upper/manifest.json", "upper"),
        ("teacher-labels/parity.json", "teacher-labels"),
    ):
        (extra / missing).unlink()
        calls.clear()
        expand_cache.stage(root, _RUNTIME, output)
        assert calls == [expected, "combine"]
    assert list(
        json.loads((root / "teacher-labels/manifest.json").read_bytes())
    ) == ["train/original.npz"]


def test_block_mismatches(tmp_path: Path) -> None:
    """Reject pin drift or conflicting destinations before launch."""
    root = tmp_path / "mounted"
    output = tmp_path / "combined"
    _original(root)
    with pytest.raises(ValueError, match="digest"):
        expand_cache.stage(root, "short", output)
    with pytest.raises(ValueError, match="pins differ"):
        expand_cache.stage(root, "c" * 64, output)
    with pytest.raises(ValueError, match="scratch"):
        expand_cache.stage(root, _RUNTIME, root / "datasets/features")
    with pytest.raises(ValueError, match="scratch"):
        expand_cache.stage(root, _RUNTIME, tmp_path)
    output.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="scratch"):
        expand_cache.stage(root, _RUNTIME, output)
    output.unlink()
    extra = root / "datasets/expansion"
    extra.mkdir(parents=True)
    (extra / "teacher-labels").symlink_to(root / "teacher-labels")
    with pytest.raises(ValueError, match="Unsafe"):
        expand_cache.stage(root, _RUNTIME, output)
