"""Check quarantine, publication boundaries and exact teacher reuse."""

import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

from examples.turn_detection import all_cache
from examples.turn_detection import all_corpora
from examples.turn_detection import prelabel
from examples.turn_detection import prepare
from examples.turn_detection import recording_pool
from examples.turn_detection import series
from minifield_training.artifacts import files
from minifield_training.core import json_io
from tests.examples import test_all_cache as cache_test

_RUNTIME = "c" * 64
_NAME = "original-" + "a" * 24


def _prefix(root: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Keep one synthetic training pair and one ineligible held-out pair."""
    engine = cache_test.setup_cache(root, monkeypatch)
    folder = root / "datasets/all"
    original = folder / "raw"
    raw = folder / "future"
    original.rename(raw)
    manifest = json.loads((raw / "manifest.json").read_bytes())
    rows = manifest["sessions"]
    plan = {
        "items": {"processed": ["b.tar"], "original": ["a.tar"]},
        "revisions": {"processed": "1", "original": "2"},
        "repositories": {"processed": "p", "original": "o"},
    }
    files.write_json(folder / "plan.json", plan)
    monkeypatch.setattr(all_corpora, "checked_plan", lambda _: plan)
    batch = folder / "staging/original-0000"
    batch.mkdir(parents=True)
    row = rows.pop("a")
    row.update(
        session_hash="a" * 64,
        ids=["a" * 64],
        batch=batch.name,
        source="original",
        speakers=["x", "y"],
        playing_steps={_NAME: 1, _NAME + "--1": 1},
    )
    rows[_NAME] = row
    rows["b"].update(source="processed", batch="processed-0000")
    hashes = {}
    for suffix in ("", "--1"):
        stem = _NAME + suffix
        key = "train/" + stem + ".npz"
        old = "train/a" + suffix + ".npz"
        path = raw / key
        (raw / old).rename(path)
        hashes[stem] = manifest["raw_files"].pop(old)
        manifest["raw_files"][key] = hashes[stem]
        (batch / path.name).write_bytes(path.read_bytes())
    manifest["items"] = plan["items"]
    files.write_json(raw / "manifest.json", manifest)
    held = {"original-" + "b" * 24: ["m", "n"], "turn-" + "d" * 24: ["k", "l"]}
    monkeypatch.setattr(recording_pool, "holdouts", lambda _: held)
    request = {
        "source": "original",
        "items": ["a.tar"],
        "revision": "2",
        "repo": "o",
        "plan": json_io.digest_file(folder / "plan.json"),
    }
    files.write_json(
        batch / "batch.json",
        {
            "request": request,
            "sessions": {
                _NAME: {**row, "hashes": hashes},
                "original-" + "b" * 24: dict(row, session_hash="b" * 64),
                "original-"
                + "e"
                * 24: dict(row, session_hash="e" * 64, speakers=["l", "k"]),
            },
        },
    )
    return engine


def test_final_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse both verified perspectives and infer the omitted batch fresh."""
    engine = _prefix(tmp_path, monkeypatch)
    pool = tmp_path / "datasets/all"
    prelabel.stage(tmp_path, _RUNTIME, 2)
    prelabel.stage(tmp_path, _RUNTIME, 1)
    assert engine.calls == 2
    assert not (pool / "raw").exists()
    assert not (pool / "full").exists()
    assert len(list((pool / "prelabels").glob("*/receipt.json"))) == 2
    (pool / "future").rename(pool / "raw")
    all_cache.stage(tmp_path, _RUNTIME, prelabels=True)
    assert engine.calls == 4
    for suffix in ("", "--1"):
        stem = _NAME + suffix
        source = pool / "prelabels" / stem / "targets.npz"
        final = pool / "teacher-labels/train" / (stem + ".npz")
        assert source.read_bytes() == final.read_bytes()


@pytest.mark.parametrize(
    "change", ["raw", "plan", "parity", "labels", "values"]
)
def test_reject_changed_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """Corruption must never silently substitute cached targets."""
    _prefix(tmp_path, monkeypatch)
    pool = tmp_path / "datasets/all"
    prelabel.stage(tmp_path, _RUNTIME, 1)
    entry = pool / "prelabels" / _NAME
    meta = entry / "receipt.json"
    saved = json.loads(meta.read_bytes())
    labels = entry / "targets.npz"
    if change == "raw":
        saved["identity"] = "another recording"
    elif change == "labels":
        labels.write_bytes(b"stale")
    elif change == "values":
        arrays = prepare.load_session(labels, saved["identity"])
        arrays["logits"][0, 0] = np.nan
        labels.unlink()
        prepare.save_session(labels, saved["identity"], arrays)
        saved["sha256"] = json_io.digest_file(labels)
    else:
        saved[change] = "f" * 64
    files.write_json(meta, saved)
    (pool / "future").rename(pool / "raw")
    with pytest.raises(ValueError, match="provenance|SHA-256|teacher arrays"):
        all_cache.stage(tmp_path, _RUNTIME, prelabels=True)
    assert not (pool / "full/manifest.json").exists()


def test_move_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raw publication during a read ends the prefix without publishing."""
    engine = _prefix(tmp_path, monkeypatch)
    pool = tmp_path / "datasets/all"

    def move(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        (pool / "future").rename(pool / "raw")
        raise FileNotFoundError

    monkeypatch.setattr(prepare, "read_session", move)
    prelabel.stage(tmp_path, _RUNTIME, 1)
    prelabel.stage(tmp_path, _RUNTIME, 1)
    assert not engine.calls
    assert not list((pool / "prelabels").glob("*/receipt.json"))


def test_raw_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject changed staged bytes before inference."""
    engine = _prefix(tmp_path, monkeypatch)
    batch = tmp_path / "datasets/all/staging/original-0000"
    (batch / (_NAME + ".npz")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Raw SHA-256"):
        prelabel.stage(tmp_path, _RUNTIME, 1)
    assert not engine.calls


def test_guarded_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """Launch one guarded child with the requested batch or recording cap."""
    guard = "TURN_MAX_RSS_GIB"
    calls: list[tuple[str | Path, ...]] = []

    def capture(*args: str | Path) -> None:
        assert os.environ[guard] == "35"
        calls.append(args)

    monkeypatch.setattr(series, "invoke", capture)
    pin = ["--runtime-sha256", _RUNTIME]
    for name, main, flags in (
        ("prelabel", prelabel.main, ["--through-batch", "22"]),
        ("all_cache", all_cache.main, ["--prelabels"]),
        ("all_cache", all_cache.main, ["--max-recordings", "2"]),
    ):
        argv = [name, "--root", "/fixture", *flags, *pin]
        monkeypatch.setattr(sys, "argv", argv)
        monkeypatch.setenv(guard, "36")
        with pytest.raises(SystemExit):
            main()
        assert not calls
        monkeypatch.delenv(guard)
        expected = (name, "--child", "--root", Path("/fixture"), *pin, *flags)
        for _ in range(2):
            main()
            assert os.environ[guard] == "35"
            assert calls == [expected]
            calls.clear()


def test_excluded_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A late cross-corpus alias can never add a key to final training."""
    engine = _prefix(tmp_path, monkeypatch)
    pool = tmp_path / "datasets/all"
    prelabel.stage(tmp_path, _RUNTIME, 1)
    raw = pool / "raw"
    (pool / "future").rename(raw)
    path = raw / "manifest.json"
    sample = json.loads(path.read_bytes())
    del sample["sessions"][_NAME]
    for suffix in ("", "--1"):
        key = "train/" + _NAME + suffix + ".npz"
        del sample["raw_files"][key]
        (raw / key).unlink()
    sample["steps"] = 4
    files.write_json(path, sample)
    all_cache.stage(tmp_path, _RUNTIME, prelabels=True)
    published = json.loads((pool / "teacher-labels/manifest.json").read_bytes())
    assert set(published) == {"train/b.npz", "train/b--1.npz"}
    assert engine.calls == 4


def _moved(pool: Path) -> Path:
    """Simulate intake after eligible streams moved but before publication."""
    raw = pool / "raw"
    raw.mkdir()
    (pool / "future/train").rename(raw / "train")
    return raw / "train"


def test_moved_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read only the launch snapshot and reuse prior entries on restart."""
    engine = _prefix(tmp_path, monkeypatch)
    pool = tmp_path / "datasets/all"
    directory = _moved(pool)
    late = directory / (_NAME + "--1.npz")
    pending = pool / "late.npz"
    late.rename(pending)
    load = prepare.load_teacher

    def arrive(*args: Any) -> Any:
        pending.rename(late)
        return load(*args)

    with monkeypatch.context() as patch:
        patch.setattr(prepare, "load_teacher", arrive)
        prelabel.stage(tmp_path, _RUNTIME, 1)
    assert engine.calls == 1
    assert not (pool / "prelabels" / (_NAME + "--1")).exists()
    prelabel.stage(tmp_path, _RUNTIME, 1)
    assert engine.calls == 2
    assert not (pool / "raw/manifest.json").exists()
    assert not (pool / "full").exists()


def test_stop_at_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finish the active stream and yield immediately to final admission."""
    engine = _prefix(tmp_path, monkeypatch)
    pool = tmp_path / "datasets/all"
    _moved(pool)
    infer = prepare.infer

    def publish(*args: Any) -> prepare.Arrays:
        (pool / "future/manifest.json").rename(pool / "raw/manifest.json")
        return infer(*args)

    monkeypatch.setattr(prepare, "infer", publish)
    prelabel.stage(tmp_path, _RUNTIME, 1)
    prelabel.stage(tmp_path, _RUNTIME, 1)
    assert engine.calls == 1
    assert len(list((pool / "prelabels").glob("*/receipt.json"))) == 1


@pytest.mark.parametrize(
    "problem", ["bytes", "symlink", "directory", "request"]
)
def test_moved_rejects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    """Moved files still require valid receipts, checksums and containment."""
    engine = _prefix(tmp_path, monkeypatch)
    pool = tmp_path / "datasets/all"
    directory = _moved(pool)
    stream = directory / (_NAME + ".npz")
    batch = pool / "staging/original-0000"
    if problem == "bytes":
        stream.write_bytes(b"changed")
    elif problem == "symlink":
        stream.unlink()
        stream.symlink_to(batch / stream.name)
    elif problem == "directory":
        directory.rename(pool / "future/train")
        directory.symlink_to(pool / "future/train")
    else:
        files.write_json(batch / "batch.json", {"request": {}})
    with pytest.raises(ValueError, match="SHA-256|Symlink|Unsafe|batch"):
        prelabel.stage(tmp_path, _RUNTIME, 1)
    assert not engine.calls
