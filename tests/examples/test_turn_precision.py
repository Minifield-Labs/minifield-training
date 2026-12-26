"""Synthetic selection and quantization-aware training checks."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.turn_detection import compressed
from examples.turn_detection import evaluate
from examples.turn_detection import merge_check
from examples.turn_detection import precision
from examples.turn_detection import qat
from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types
from tests.examples import turn_artifacts as artifacts


def test_held_out_completion(tmp_path: Path) -> None:
    """Validation, held-out replay and the BF16 merge publish separately."""
    (tmp_path / "model").mkdir()
    (tmp_path / "evaluations").mkdir()
    manifest = tmp_path / "model/manifest.json"
    manifest.touch()
    trace = tmp_path / "evaluations/test.npz"
    trace.touch()
    files.write_json(tmp_path / "summary.json", {"agreement/accuracy": 1.0})
    assert not precision.test_complete(tmp_path, "int4")
    files.write_json(
        tmp_path / "summary.json", {"test": {"agreement/accuracy": 1.0}}
    )
    assert precision.test_complete(tmp_path, "int4")
    assert not precision.test_complete(tmp_path, "bf16")
    (tmp_path / "evaluations/merge.json").touch()
    assert precision.test_complete(tmp_path, "bf16")
    for path in (manifest, trace):
        path.unlink()
        assert not precision.test_complete(tmp_path, "int4")
        path.touch()


def test_selection_requires_equal_validation_timelines(tmp_path: Path) -> None:
    """Prefer the accurate full run and reject changes in playback or inputs."""
    records = train_data.tiny(1, mode="full")["validation"]
    sessions, offsets, teacher, labels, playback = evaluate.timeline(records)
    candidates = []
    expected = []
    for mode, f1 in (("lora", 0.0), ("full", 1.0), ("upper", 0.0)):
        run = tmp_path / mode
        candidates.append((mode, run))
        expected.append(artifacts.candidate(run, mode, 5, f1))
        directory = run / "evaluations"
        directory.mkdir()
        np.savez(
            directory / "validation-00000005.npz",
            sessions=np.asarray(sessions),
            offsets=offsets,
            teacher_logits=teacher,
            labels=labels,
            playing=playback,
            student_logits=teacher
            if mode == "full"
            else np.roll(teacher, 1, -1),
        )
    output = tmp_path / "precision"
    winner = precision.select(candidates, records, output, "a")
    assert files.read_json(output, "selection.json") == {
        "candidates": expected,
        "selected": expected[1],
        "data_sha256": "a",
    }
    delta = merge_check.compare(
        tmp_path / "lora/evaluations/validation-00000005.npz",
        tmp_path / "full/evaluations/validation-00000005.npz",
    )
    assert delta["class_changes"] == len(teacher)
    assert delta["macro_f1_before"] == 0.0
    assert delta["macro_f1_after"] == 1.0
    assert winner.mode == "full"
    assert winner.macro_f1 == 1.0
    with pytest.raises(ValueError, match="inputs changed"):
        precision.select(candidates, records, output, "b")
    np.savez(
        tmp_path / "full/evaluations/validation-00000005.npz",
        sessions=np.asarray(sessions),
        offsets=offsets,
        teacher_logits=teacher,
        labels=labels,
        playing=~playback,
        student_logits=teacher,
    )
    with pytest.raises(ValueError, match="Validation trace"):
        precision.select(candidates, records, output, "a")


def test_qat_roundtrip(tmp_path: Path) -> None:
    """Train two synthetic updates and compare the stored model with the STE."""
    cfg, layout, base = train_model.tiny(mode="full")
    records = train_data.tiny(1, mode="full")
    prepared = compressed.apply(base, "int4", skip_lora=True)
    out = tmp_path / "training"

    def fit(limit: int | None) -> types.Parameters | None:
        return qat.fit(
            cfg,
            layout,
            prepared,
            records,
            out,
            {"source": "synthetic"},
            "fixture",
            platform="cpu",
            smoke=True,
            max_steps=limit,
        )

    assert fit(1) is None
    factors = fit(None)
    assert factors is not None
    assert any(
        np.any(np.asarray(v))
        for k, v in factors.items()
        if k.endswith(".lora_B")
    )
    effective = compressed.merge(prepared, factors, 64.0, qat=True)
    dense = compressed.merge(base, factors, 64.0)
    destination = tmp_path / "int4"
    compressed.save(destination, dense, "int4", {"source": "synthetic"})
    restored = compressed.load(destination, base, "int4")
    assert restored.keys() == effective.keys() == base.keys()
    for name, leaf in restored.items():
        assert leaf.dtype == jnp.bfloat16
        np.testing.assert_array_equal(leaf, effective[name], err_msg=name)


def test_bf16_merge_resolution() -> None:
    """At unity, a 1e-4 correction vanishes while a 0.01 change survives."""
    total, lost = merge_check.rounding_counts(
        jnp.ones((1, 3), jnp.bfloat16),
        jnp.asarray([[0.0, 1e-4, 0.01]], jnp.float32),
        jnp.ones((1, 1), jnp.float32),
        1.0,
    )
    assert int(total) == 2 and int(lost) == 1


def test_replay_uses_stored_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """INT8 rounds a 1/512 difference to zero at unit row maximum."""
    cfg, layout, base = train_model.tiny(mode="full")
    data = train_data.tiny(1, mode="full")
    files.write_json(tmp_path / "selection.json", {"selected": "fixture"})
    source: dict[str, object] = {
        "variant": "int8",
        "selection_sha256": json_io.digest_file(tmp_path / "selection.json"),
        "format": "minifield.turn-precision/1",
    }
    key = "model.language_model.embed_tokens.weight"
    first, second = layout.choices[:2]
    table = np.array(base[key])
    table[[first, second]] = 0
    table[[first, second], 0] = 1
    table[second, 1] = 1 / 512
    base[key] = jnp.asarray(table)
    compressed.save(tmp_path / "int8/model", base, "int8", source)
    shapes = jax.eval_shape(lambda: base)
    monkeypatch.setattr(
        train_model, "full_template", lambda _: (cfg, layout, shapes)
    )
    _, _, restored = precision.load_export(tmp_path, tmp_path, "int8")
    assert np.asarray(restored[key])[second, 1] == 0.0
    metrics = precision.score(
        cfg, layout, restored, data["validation"], tmp_path, "validation"
    )
    assert metrics["agreement/steps"] == 7.0
    with np.load(tmp_path / "validation.npz") as trace:
        logits = np.asarray(trace["student_logits"])
        np.testing.assert_array_equal(logits[:, 0], logits[:, 1])
        assert np.any(logits[:, 0])
    precision.score(cfg, layout, base, data["validation"], tmp_path, "base")
    with np.load(tmp_path / "base.npz") as trace:
        control = np.asarray(trace["student_logits"])
        assert np.any(control[:, 0] != control[:, 1])
    files.write_json(tmp_path / "selection.json", {"selected": "changed"})
    with pytest.raises(ValueError, match="selection"):
        precision.load_export(tmp_path, tmp_path, "int8")
