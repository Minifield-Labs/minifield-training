"""Whole-epoch ordering and checkpoint continuation over bounded mel blocks."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.turn_detection import full_blocks
from examples.turn_detection import full_gradient
from examples.turn_detection import full_state
from examples.turn_detection import train_data
from examples.turn_detection import train_full
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types
from minifield_training.optimizers import adafactor


def _corpus(root: Path) -> Path:
    """Make 3 separate 610 KiB training sessions and two small holdouts."""
    data = root / "full"
    manifest = {}
    for key in ("train/a", "train/b", "train/c", "validation/d", "test/e"):
        path = data / f"{key}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        n = 38 if key.startswith("train/") else 3
        times = np.arange(n, dtype=np.float32)
        classes = np.zeros(n, int)
        classes[-1] = 1
        np.savez(
            path,
            mode=np.asarray("full"),
            audio=np.broadcast_to(times[:, None, None], (n, 32, 128)),
            playing=times % 2 == 0,
            logits=np.eye(8, dtype=np.float32)[classes],
        )
        manifest[f"{key}.npz"] = json_io.digest_file(path)
    files.write_json(data / "manifest.json", manifest)
    return data


def test_streaming_epoch_and_skip(tmp_path: Path) -> None:
    """Carry partial batches across blocks and preserve every causal view."""
    data = _corpus(tmp_path)
    output = tmp_path / "run"
    held, blocks = full_blocks.load(data, output, 8, 2, 1)
    assert set(held) == {"validation", "test"}
    assert blocks.balance == (1.0,) + (3.0,) * 7
    assert blocks.windows == 15
    strategy = train_data.batches(4, 10, 768, mode="full")
    updates = list(blocks.updates(strategy, 43, 0))
    assert [len(u.example_ids) for u in updates] == [4, 4, 4, 3]
    ids = [key for u in updates for key in u.example_ids]
    assert sorted(ids) == sorted(
        f"{s}:{i}" for s in "abc" for i in range(0, 38, 8)
    )
    assert ids != [
        key for u in blocks.updates(strategy, 44, 0) for key in u.example_ids
    ]
    for update in updates:
        arrays = update.microbatches
        for i, key in enumerate(update.example_ids):
            start = int(key.split(":")[1])
            mask = np.asarray(arrays["score"][0, i])
            audio = np.asarray(arrays["audio"][0, i, -10:, 0, 0])
            np.testing.assert_array_equal(
                audio[mask], np.arange(start, min(start + 8, 38))
            )
    assert not np.asarray(updates[-1].microbatches["score"][0, 3]).any()
    # The first five rows share a recording. Cursor 2 consumes eight rows.
    (data / "train" / f"{ids[0][0]}.npz").write_bytes(b"invalid")
    _, resumed = full_blocks.load(data, output, 8, 2, 1)
    assert resumed.index_sha256 == blocks.index_sha256
    for cursor in (2, 3):
        tail = list(resumed.updates(strategy, 43, cursor))
        for a, b in zip(updates[cursor:], tail, strict=True):
            assert a.example_ids == b.example_ids
            for key, values in a.microbatches.items():
                np.testing.assert_array_equal(values, b.microbatches[key])
    with pytest.raises(ValueError, match="SHA-256"):
        next(resumed.updates(strategy, 43, 0))
    with pytest.raises(ValueError, match="inputs changed"):
        full_blocks.load(data, output, 8, 2, 2)


def test_reject_incomplete_cache(tmp_path: Path) -> None:
    """Oversized sessions and modified holdouts cannot enter a block run."""
    data = _corpus(tmp_path)
    path = data / "train/a.npz"
    np.savez_compressed(path, audio=np.zeros((65, 32, 128), np.float32))
    manifest = json.loads((data / "manifest.json").read_bytes())
    manifest["train/a.npz"] = json_io.digest_file(path)
    files.write_json(data / "manifest.json", manifest)
    with pytest.raises(ValueError, match="exceeds block"):
        full_blocks.load(data, tmp_path / "run", 8, 2, 1)
    (data / "test/e.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        full_blocks.load(data, tmp_path / "run", 8, 2, 1)


def test_periodic_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the actual Adafactor loop and compare every restored state leaf."""
    data = _corpus(tmp_path)
    cfg, layout, _ = train_model.tiny(mode="full")

    def initial() -> types.Parameters:
        return {"matrix": jnp.ones((16, 16), jnp.bfloat16)}

    def gradient(
        params: types.Parameters, batch: types.DeviceBatch
    ) -> tuple[jax.Array, types.Parameters]:
        value = 1 + batch["audio"][0, -1, 0, 0]
        return value, {"matrix": jnp.full_like(params["matrix"], value)}

    monkeypatch.setattr(
        train_model, "load", lambda *_a, **_k: (cfg, layout, initial())
    )
    monkeypatch.setattr(full_gradient, "build", lambda *_a, **_k: gradient)

    def run(name: str, count: int, interval: int) -> None:
        assert (
            train_full.run(
                model=tmp_path,
                data=data,
                output=tmp_path / name,
                steps=8,
                context=2,
                rows=2,
                epochs=3,
                platform="cpu",
                block_mib=1,
                checkpoint_every=interval,
                max_steps=count,
                trace_phases=True,
            )
            is None
        )

    run("continuous", 6, 2)
    run("resumed", 3, 2)
    run("resumed", 3, 4)
    saved = tmp_path / "resumed/checkpoints"
    assert sorted(p.name for p in saved.glob("step-*")) == [
        f"step-{i:08d}" for i in (2, 3, 4, 6)
    ]
    identity = json_io.digest_file(tmp_path / "continuous/run.json")
    states = [
        full_state.restore(
            tmp_path / name / "checkpoints",
            adafactor.initialize(initial()),
            6,
            identity,
        )
        for name in ("continuous", "resumed")
    ]
    for a, b in zip(*states, strict=True):
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    rates = []
    for name in ("continuous", "resumed"):
        lines = (tmp_path / name / "events.jsonl").read_text().splitlines()
        rates.append(
            [
                row["learning_rate"]
                for line in lines
                if "loss" in (row := json.loads(line))
            ]
        )
    assert rates[0] == rates[1] and len(set(rates[0])) == 6
