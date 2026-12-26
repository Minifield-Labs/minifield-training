"""Whole-epoch ordering and checkpoint continuation over bounded mel blocks."""

import json
from pathlib import Path
import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.turn_detection import compressed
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


def _streams(data: Path) -> full_blocks.Streams:
    streams = {}
    for path in (data / "train").glob("*.npz"):
        with np.load(path, allow_pickle=False) as archive:
            streams["train/" + path.name] = full_blocks.stream_info(
                path, json_io.digest_file(path), archive["logits"]
            )
    return streams


def test_legacy_resume_preserves_unbound_output(tmp_path: Path) -> None:
    """An accidental launch against another dataset must leave a run intact."""
    legacy = _corpus(tmp_path / "legacy")
    output = tmp_path / "run"
    _, first = full_blocks.load(legacy, output, 8, 2, 1)
    other = _corpus(tmp_path / "other")
    extra = other / "train/extra.npz"
    extra.write_bytes((other / "train/a.npz").read_bytes())
    manifest = other / "manifest.json"
    hashes = json.loads(manifest.read_bytes())
    hashes["train/extra.npz"] = json_io.digest_file(extra)
    files.write_json(manifest, hashes)
    full_blocks.publish(other, _streams(other))
    with pytest.raises(ValueError, match="inputs changed"):
        full_blocks.load(other, output, 8, 2, 1)
    _, resumed = full_blocks.load(legacy, output, 8, 2, 1)
    assert first.index_sha256 == resumed.index_sha256
    full_blocks.publish(legacy, _streams(legacy))
    full_blocks.load(legacy, output, 8, 2, 1)
    assert not (output / "stream-source.json").exists()


def test_holdout_failure_precedes_binding(tmp_path: Path) -> None:
    """Holdout admission must finish before publishing a new source lock."""
    data = _corpus(tmp_path)
    output = tmp_path / "run"
    full_blocks.publish(data, _streams(data))
    (data / "validation/d.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        full_blocks.load(data, output, 8, 2, 1)
    assert not (output / "stream-source.json").exists()
    assert not (output / "blocks.json").exists()


def test_sidecar_and_one_block_ahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep legacy index bytes and touch only the admitted update range."""
    data = _corpus(tmp_path)
    strategy = train_data.batches(4, 10, 768, mode="full")
    _, direct = full_blocks.load(data, tmp_path / "direct", 8, 2, 1)
    ids = [u.example_ids for u in direct.updates(strategy, 43, 0)]
    streams = _streams(data)
    full_blocks.publish(data, streams)
    full_blocks.publish(data, streams)
    original = Path.read_bytes
    second = threading.Event()
    seen: list[Path] = []

    def track(path: Path) -> bytes:
        if path.parent == data / "train":
            assert threading.current_thread() != threading.main_thread()
            seen.append(path)
            if len(seen) == 2:
                second.set()
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", track)
    output = tmp_path / "run"
    _, fast = full_blocks.load(data, output, 8, 2, 1)
    assert not seen
    assert fast.index_sha256 == direct.index_sha256
    assert fast.balance == direct.balance
    prefix = list(fast.updates(strategy, 43, 0, end_update=1))
    assert [u.example_ids for u in prefix] == ids[:1]
    assert len(seen) == 1
    seen.clear()
    source = fast.updates(strategy, 43, 0)
    assert next(source).example_ids == ids[0]
    assert second.wait(timeout=5) and len(seen) == 2
    assert [u.example_ids for u in source] == ids[1:]
    assert len(seen) == len(set(seen)) == 3
    seen.clear()
    _, resumed = full_blocks.load(data, output, 8, 2, 1)
    actual = resumed.updates(strategy, 43, 2, end_update=3)
    assert [u.example_ids for u in actual] == ids[2:3]
    assert len(seen) == 2
    (data / "streams.json").unlink()
    with pytest.raises(ValueError, match="stream source"):
        full_blocks.load(data, output, 8, 2, 1)


@pytest.mark.parametrize("field", ["bytes", "class_counts", "steps", "sha256"])
def test_stream_readback(tmp_path: Path, field: str) -> None:
    """Check payload identity, shapes and derived counts before first use."""
    data = _corpus(tmp_path)
    streams = _streams(data)
    for key, info in streams.items():
        if field == "bytes":
            info["bytes"] += 1
        elif field == "class_counts":
            info["class_counts"] = [1, 37] + [0] * 6
        elif field == "steps":
            info["steps"] -= 1
            info["class_counts"][0] -= 1
        else:
            (data / key).write_bytes(b"truncated")
    full_blocks.publish(data, streams)
    _, blocks = full_blocks.load(data, tmp_path / "run", 8, 2, 1)
    batches = train_data.batches(4, 10, 768, mode="full")
    with pytest.raises(ValueError, match="SHA-256|size|targets"):
        next(blocks.updates(batches, 43, 0))


def test_stream_authentication(tmp_path: Path) -> None:
    """Require exact manifest membership and a valid payload checksum."""
    data = _corpus(tmp_path)
    streams = _streams(data)
    with pytest.raises(ValueError, match="inventory"):
        full_blocks.publish(data, {})
    full_blocks.publish(data, streams)
    path = data / "streams.json"
    index = json.loads(path.read_bytes())
    index["streams"]["train/a.npz"]["bytes"] += 1
    files.write_json(path, index)
    with pytest.raises(ValueError, match="checksum"):
        full_blocks.load(data, tmp_path / "run", 8, 2, 1)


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
    monkeypatch.setattr(
        train_model, "load", lambda *a, **k: pytest.fail("Reloaded base")
    )
    monkeypatch.setattr(
        train_model,
        "full_template",
        lambda _: (cfg, layout, jax.eval_shape(initial)),
    )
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
    files.write_json(
        tmp_path / "resumed/selected.json",
        {
            "identity": identity,
            "selected_step": 6,
            "checkpoint": "checkpoints/step-00000006",
        },
    )
    _, _, winner = compressed.load_winner("full", saved.parent, tmp_path)
    np.testing.assert_array_equal(winner["matrix"], states[0].params["matrix"])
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
