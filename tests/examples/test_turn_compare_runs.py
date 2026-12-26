"""Synthetic held-out replay and comparison resume coverage."""

import json
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.turn_detection import compare_runs
from examples.turn_detection import compressed
from examples.turn_detection import decisions
from examples.turn_detection import precision
from examples.turn_detection import series
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.engine import training_run
from minifield_training.kernels import types
from minifield_training.layers import lora


def _trace(path: Path) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    logits = np.eye(8, dtype=np.float32)[[1, 7, 3, 4]]
    np.savez(
        path,
        teacher_logits=logits,
        student_logits=logits,
        playing=np.asarray([False, False, True, True]),
        labels=np.asarray([-1, -1, 3, 4]),
        offsets=np.asarray([0, 2, 4]),
        sessions=np.asarray(["turn-" + "a" * 24, "turn-" + "a" * 24 + "--1"]),
    )


@pytest.mark.parametrize("variant", ["A", "B", "int4"])
def test_incremental_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """Keep test predictions and extend only the missing external split."""
    if variant == "int4":
        run = tmp_path / "checkpoints/precision/int4"
        descriptor = run / "model/manifest.json"
        path = run / "evaluations/test.npz"
    else:
        run = series.paths(tmp_path)["B"]
        descriptor = run / (
            "run.json" if variant == "A" else "adapter/config.json"
        )
        stem = "base" if variant == "A" else "adapted"
        path = run / "evaluations" / f"{stem}-test.npz"
    descriptor.parent.mkdir(parents=True)
    files.write_json(descriptor, {"revision": 1})
    _trace(path)
    loader = mock.Mock(return_value=train_model.tiny(mode="full"))
    owner, name = {
        "A": (train_model, "load"),
        "B": (compressed, "load_winner"),
        "int4": (precision, "load_export"),
    }[variant]
    monkeypatch.setattr(owner, name, loader)
    monkeypatch.setattr(decisions, "measure", lambda *a: {"correct": 43})
    devices: list[tuple[int, str]] = []
    monkeypatch.setattr(
        training_run, "require_devices", lambda *a: devices.append(a)
    )
    result = compare_runs.compare(tmp_path, variant, platform="gpu")
    model = tmp_path / "models/d1-omni"
    if variant == "A":
        loader.assert_called_once_with(model, mode="full")
    elif variant == "B":
        loader.assert_called_once_with("lora", run, model)
    else:
        loader.assert_called_once_with(run.parent, model, variant)
    assert result["independent"] is None
    assert result["replay"]["actions"]["respond/matched"] == 1
    assert result["paths"]["test"] == path.relative_to(tmp_path).as_posix()
    assert result["decisions"]["correct"] == 43
    targets = tmp_path / "datasets/independent/teacher-labels"
    (targets / "test").mkdir(parents=True)
    hashes = {}
    for suffix, codes in (("", [1, 7]), ("--1", [3, 4])):
        key = "test/turn-" + "a" * 24 + suffix + ".npz"
        np.savez(
            targets / key,
            logits=np.eye(8, dtype=np.float32)[codes],
            decoded=np.asarray([0, 0], np.int32),
        )
        hashes[key] = json_io.digest_file(targets / key)
    files.write_json(targets / "manifest.json", hashes)
    folder = tmp_path / "evaluations/comparison" / variant
    monkeypatch.setattr(
        decisions, "measure", lambda *a: pytest.fail("Rerouted")
    )
    monkeypatch.setattr(train_data, "read", lambda *a, **k: ({"test": []}, "x"))
    monkeypatch.setattr(
        precision, "score", lambda *a: _trace(folder / "external.npz")
    )
    result = compare_runs.compare(
        tmp_path, variant, external=True, platform="gpu"
    )
    assert result["independent"]["corpora"]["turn"]["annotated"]["steps"] == 2
    decoded = result["independent_decoded"]["corpora"]["turn"]
    assert decoded["annotated"]["paired"]["teacher"] == 0
    assert decoded["annotated"]["paired"]["student"] == 1
    assert result["decoded_trace_sha256"] == result["sha256"]["external"]
    assert json.loads((folder / "metrics.json").read_bytes()) == result
    monkeypatch.setattr(precision, "score", lambda *a: pytest.fail("Rescored"))
    assert (
        compare_runs.compare(tmp_path, variant, external=True, platform="gpu")
        == result
    )
    legacy = {k: v for k, v in result.items() if "decoded" not in k}
    files.write_json(folder / "metrics.json", legacy)
    assert (
        compare_runs.compare(tmp_path, variant, external=True, platform="gpu")
        == result
    )
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="trace changed"):
        compare_runs.compare(tmp_path, variant, platform="gpu")
    assert devices == [(1, "gpu"), (1, "gpu")]


def _native_cache(directory: Path, mode: str) -> str:
    """Only test windows are decodable, but all files have real hashes."""
    hashes = {}
    dims = (32, 128) if mode == "full" else (4, 768)
    for split in train_data.SPLITS:
        key = f"{split}/{split}.npz"
        path = directory / key
        path.parent.mkdir(parents=True)
        if split == "test":
            np.savez(
                path,
                mode=mode,
                audio=np.zeros((7, *dims), np.float32),
                playing=np.arange(7) % 2 == 0,
                logits=np.eye(8, dtype=np.float32)[:7],
            )
        else:
            path.write_bytes(b"verified but never decoded")
        hashes[key] = json_io.digest_file(path)
    files.write_json(directory / "manifest.json", hashes)
    return json_io.digest(hashes)


@pytest.mark.parametrize(
    "variant,mode,cache,code",
    [
        ("C", "lora", "features", 3),
        ("D", "upper", "upper", 4),
        ("E", "full", "full", 7),
    ],
)
def test_selected_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    mode: str,
    cache: str,
    code: int,
) -> None:
    """Trace a different rank-one projection for each native checkpoint."""
    run = series.paths(tmp_path)[variant]
    descriptor = run / (
        "selected.json" if variant == "E" else "adapter/config.json"
    )
    descriptor.parent.mkdir(parents=True)
    files.write_json(descriptor, {"revision": 1})
    files.write_json(
        run / "run.json",
        {
            "data_sha256": _native_cache(tmp_path / "datasets" / cache, mode),
            "settings": {"rows": 1, "steps": 3, "context": 1},
        },
    )
    stem = "model.audio_projector.linear_1"
    weight = stem + ".weight"
    column = jnp.eye(8)[:, code : code + 1]
    if mode == "full":
        loader = mock.Mock(return_value=(None, None, {weight: 2 * column}))
        monkeypatch.setattr(compressed, "load_winner", loader)
    else:
        base = {weight: jnp.zeros_like(column)}
        factors = {stem + ".lora_A": jnp.ones((1, 1)), stem + ".lora_B": column}
        loader = mock.Mock(return_value=(factors, 2.0))
        monkeypatch.setattr(compressed, "load_adapter", loader)
        monkeypatch.setattr(
            train_model, "load", lambda *a, **k: (None, None, base)
        )

    def predict(
        cfg: object,
        layout: object,
        frozen: types.Parameters,
        params: types.Parameters,
        batch: types.DeviceBatch,
        **options: object,
    ) -> jax.Array:
        del cfg, layout
        inputs = batch["input_ids"][..., None].astype(jnp.float32)
        if mode == "full":
            assert options == {"scan": True}
            return inputs @ params[weight].T
        assert options == {"alpha": 2.0, "upper": mode == "upper"}
        return lora.project(inputs, frozen, params, weight, alpha=2.0)

    name = "full_forward" if mode == "full" else "forward"
    monkeypatch.setattr(train_model, name, predict)
    monkeypatch.setattr(
        decisions,
        "measure",
        lambda _, cfg, w: {"code": int(w[weight].argmax())},
    )
    result = compare_runs.compare(tmp_path, variant)
    if mode == "full":
        loader.assert_called_once_with(mode, run, tmp_path / "models/d1-omni")
    else:
        loader.assert_called_once_with(mode, run)
    assert result["decisions"]["code"] == code
    assert result["replay"]["agreement"]["steps"] == 7
    expected = np.zeros((7, 8), np.float32)
    expected[::2, code] = 2
    with np.load(run / "evaluations/adapted-test.npz") as trace:
        np.testing.assert_array_equal(trace["student_logits"], expected)


def test_native_cache_must_match_training_digest(tmp_path: Path) -> None:
    """Reject an explicit cache that differs from the selected trial."""
    files.write_json(
        tmp_path / "run.json",
        {"settings": {"steps": 32, "context": 8}, "data_sha256": "original"},
    )
    cache = tmp_path / "combined/features"
    _native_cache(cache, "lora")
    with pytest.raises(ValueError, match="differs from training"):
        compare_runs.native(
            tmp_path,
            tmp_path,
            "lora",
            tmp_path,
            tmp_path / "test.npz",
            cache=cache,
        )
    assert not (tmp_path / "test.npz").exists()
