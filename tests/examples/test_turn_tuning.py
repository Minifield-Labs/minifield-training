"""Exercise immutable enrollment, validation pairing and staged resumption."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from examples.turn_detection import combine
from examples.turn_detection import series
from examples.turn_detection import train
from examples.turn_detection import train_model
from examples.turn_detection import tuning
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.models.d1_omni import pretrained

_PIN = "1" * 40


def _cache(directory: Path, extra: bool = False) -> str:
    inventory = {}
    for split in ("train", "validation", "test"):
        path = directory / split / f"{split}.npz"
        path.parent.mkdir(parents=True)
        path.write_bytes(
            b"extra" if extra and split == "train" else b"original"
        )
        inventory[f"{split}/{path.name}"] = json_io.digest_file(path)
    files.write_json(directory / "manifest.json", inventory)
    return hashlib.sha256(json_io.canonical(inventory).encode()).hexdigest()


def _finish(run: Path, settings: train.Settings, digest: str) -> None:
    recipe = {
        "format": "minifield.turn-lora/1",
        "source": dataclasses.asdict(pretrained.BASE),
        "settings": dataclasses.asdict(settings),
        "states": train_model.STATES,
        "data_sha256": digest,
        "alpha": 2 * settings.rank,
    }
    (run / "adapter").mkdir(parents=True)
    (run / "evaluations").mkdir()
    assets = run / "adapter/model.safetensors"
    assets.write_bytes(b"synthetic export")
    files.write_json(run / "run.json", recipe)
    files.write_json(
        run / "adapter/config.json",
        {
            **recipe,
            "step": 8,
            "files": {assets.name: json_io.digest_file(assets)},
        },
    )
    (run / "events.jsonl").write_text('{"epoch_size":4}\n{"selected_step":8}\n')
    eye = np.eye(8, dtype=np.float32)
    np.savez(
        run / "evaluations/validation-00000008.npz",
        sessions=np.asarray(["first"]),
        offsets=np.asarray([0, 8]),
        teacher_logits=eye,
        student_logits=eye,
        labels=np.full(8, -1),
        playing=np.arange(8) % 2 == 0,
    )


def _setup(root: Path) -> str:
    for stage in ("comparison", "challenge"):
        directory = root / "evaluations" / stage
        directory.mkdir(parents=True)
        files.write_json(directory / "summary.json", ["published"])
    digest = _cache(root / "datasets/features")
    _finish(series.paths(root)["B"], train.Settings(1), digest)
    return digest


def test_probe_and_immutable_reentry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completed report survives a new checkout and detects changed bytes."""
    digest = _setup(tmp_path)
    calls: list[str] = []

    def launch(module: str, *args: str | Path) -> None:
        calls.append(module)
        assert module == "train" and "--test" not in args
        run = Path(args[args.index("--output") + 1])
        assert args[args.index("--platform") + 1] == "tpu"
        assert args[args.index("--rank") + 1] == "128"
        if "--max-steps" in args:
            assert "--trace-phases" in args
            step = run / "checkpoints/step-00000002"
            step.mkdir(parents=True)
            files.write_json(step / "manifest.json", {})
        else:
            _finish(run, tuning.TRIALS["all128"], digest)

    monkeypatch.setattr(series, "invoke", launch)
    with pytest.raises(ValueError, match="Missing trial enrollment"):
        tuning.tune(tmp_path, ["all128"], _PIN, verify_only=True)
    assert not (tmp_path / "checkpoints/tuning").exists()
    for _ in range(2):
        tuning.tune(tmp_path, ["all128"], _PIN, probe_only=True)
    with pytest.raises(ValueError, match="lost its adapter"):
        tuning.tune(tmp_path, ["all128"], _PIN, verify_only=True)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="original revision"):
        tuning.tune(tmp_path, ["all128"], "2" * 40)
    tuning.tune(tmp_path, ["all128"], _PIN)
    tuning.tune(tmp_path, ["all128"], "2" * 40)
    tuning.tune(tmp_path, ["all128"], _PIN, verify_only=True)
    assert len(calls) == 2
    result = json.loads(
        (tmp_path / "evaluations/tuning/all128.json").read_bytes()
    )
    assert result["trial"]["revision"] == _PIN
    assert result["candidates"][0]["delta"]["agreement"]["macro_f1"] == 0
    run = tmp_path / "checkpoints/tuning/all128"
    (run / "adapter/model.safetensors").write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        tuning.tune(tmp_path, ["all128"], _PIN)


def test_relocated_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the same paired validation receipt at a different mount."""
    root = tmp_path / "first"
    digest = _setup(root)

    def launch(module: str, *args: str | Path) -> None:
        assert module == "train"
        run = Path(args[args.index("--output") + 1])
        _finish(run, tuning.TRIALS["lr32"], digest)

    monkeypatch.setattr(series, "invoke", launch)
    tuning.tune(root, ["lr32"], _PIN)
    receipt = Path("evaluations/tuning/lr32.json")
    original = (root / receipt).read_bytes()
    report = json.loads(original)
    for row in (report["reference"], report["candidates"][0]):
        assert not Path(row["path"]).is_absolute()
        assert (root / row["path"]).is_file()
    moved = root.rename(tmp_path / "second")
    tuning.tune(moved, ["lr32"], _PIN, verify_only=True)
    assert (moved / receipt).read_bytes() == original


def test_distinct_data_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only expanded training receives the verified scratch cache."""
    root = tmp_path / "experiment"
    original = _setup(root)
    scratch = tmp_path / "combined"
    expanded = _cache(scratch / "features", extra=True)
    with pytest.raises(ValueError, match="combined"):
        tuning.tune(root, ["expanded32"], _PIN)
    checks: list[bool] = []

    def verify(source: Path, output: Path) -> None:
        assert source == root and output == scratch
        checks.append(True)

    def launch(module: str, *args: str | Path) -> None:
        assert module == "train" and "--max-steps" not in args
        run = Path(args[args.index("--output") + 1])
        added = run.name == "expanded32"
        assert args[args.index("--data") + 1] == (
            scratch / "features" if added else root / "datasets/features"
        )
        _finish(run, tuning.TRIALS[run.name], expanded if added else original)

    monkeypatch.setattr(series, "invoke", launch)
    monkeypatch.setattr(combine, "verify", verify)
    tuning.tune(root, ["lr32", "expanded32"], _PIN, combined=scratch)
    tuning.tune(root, ["expanded32"], _PIN, combined=scratch, verify_only=True)
    assert checks == [True, True]
    with pytest.raises(ValueError, match="distinct"):
        tuning.tune(root, ["lr32", "lr32"], _PIN)


def test_interrupted_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the enrolled revision can finish an interrupted adapter reload."""
    digest = _setup(tmp_path)
    run = tmp_path / "checkpoints/tuning/lr32"
    events = run / "events.jsonl"
    calls: list[str] = []

    def launch(module: str, *args: str | Path) -> None:
        calls.append(module)
        if "--max-steps" in args:
            _finish(run, tuning.TRIALS["lr32"], digest)
            events.write_bytes(b'{"epoch_size":4}\n')
        else:
            events.write_bytes(b'{"epoch_size":4}\n{"selected_step":8}\n')

    monkeypatch.setattr(series, "invoke", launch)
    tuning.tune(tmp_path, ["lr32"], _PIN, probe_only=True)
    with pytest.raises(ValueError, match="original revision"):
        tuning.tune(tmp_path, ["lr32"], "2" * 40)
    tuning.tune(tmp_path, ["lr32"], _PIN)
    assert calls == ["train", "train"]
    assert (tmp_path / "evaluations/tuning/lr32.json").is_file()


def test_probe_skips_exported_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short run can export during the probe. Leave reporting to training."""
    digest = _setup(tmp_path)
    calls: list[str] = []

    def launch(module: str, *args: str | Path) -> None:
        calls.append(module)
        assert "--max-steps" in args
        _finish(
            tmp_path / "checkpoints/tuning/lr32", tuning.TRIALS["lr32"], digest
        )

    monkeypatch.setattr(series, "invoke", launch)
    for _ in range(2):
        tuning.tune(tmp_path, ["lr32"], _PIN, probe_only=True)
        assert calls == ["train"]
    assert not (tmp_path / "evaluations/tuning").exists()
