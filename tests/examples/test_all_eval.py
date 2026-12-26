"""Exercise immutable full-run publication and both CPU diagnostics."""

from pathlib import Path
import shutil

import pytest

from examples.turn_detection import all_eval
from examples.turn_detection import compressed
from examples.turn_detection import cue_timing
from examples.turn_detection import finalist
from examples.turn_detection import independent
from examples.turn_detection import paired_external
from examples.turn_detection import replay
from examples.turn_detection import train_full
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.engine import training_run
from tests.examples import test_turn_cue_timing as cue_test
from tests.examples import test_turn_paired_external as paired_test

_REVISION = "a" * 40
_NAME = "full-all-run_1"


def _write(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    files.write_json(path, value)
    return json_io.digest_file(path)


def _prepare(
    root: Path, trace: Path, *, steps: int = 32, context: int = 8
) -> Path:
    run = root / "checkpoints/full-all/run_1"
    held = {
        f"{split}/{i}.npz": str(i)
        for split in ("test", "validation")
        for i in range(6)
    }
    data = root / "datasets"
    _write(
        data / "all/cache.json",
        {
            "original": _write(data / "full/manifest.json", held),
            "training": _write(data / "all/raw/manifest.json", {}),
        },
    )
    identity = _write(
        run / "run.json",
        {
            "format": "minifield.turn-full/1",
            "settings": {
                "metric": "agreement/macro_f1",
                "steps": steps,
                "context": context,
            },
            "blocks_sha256": _write(run / "blocks.json", {}),
            "data_sha256": _write(
                data / "all/full/manifest.json",
                {**held, "train/session.npz": "training"},
            ),
        },
    )
    key = "checkpoints/step-00000042"
    _write(
        run / "selected.json",
        {
            "identity": identity,
            "selected_step": 42,
            "checkpoint": key,
        },
    )
    _write(run / key / "manifest.json", {"identity": identity, "step": 42})
    _write(run / "evaluations/validation-00000042.json", {})
    _write(
        run / "evaluations/adapted-test.json",
        {
            "agreement/" + k: v
            for k, v in replay.trace(trace)["agreement"].items()
        },
    )
    shutil.copyfile(trace, run / "evaluations/adapted-test.npz")
    _write(
        run / "evaluations/native-test-receipt.json",
        train_full.native_receipt(run, 42),
    )
    return run


def test_full_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse the original external and annotated timelines under a new name."""
    paired_test.fixtures(tmp_path)
    challenge = cue_test.sample(tmp_path, "challenge")
    base = tmp_path / "evaluations/comparison/E/external.npz"
    before = json_io.digest_file(base)
    external = tmp_path / "evaluations/tuning/finalist/native/independent.npz"
    run = _prepare(tmp_path, external)
    requests: list[Path] = []

    def measure(_: Path, weights: object, test: Path, stage: Path) -> object:
        assert weights == "selected"
        for path, key in ((external, "independent"), (challenge, "challenge")):
            shutil.copyfile(path, stage / f"{key}.npz")
            _write(stage / f"{key}.json", {})
        return {
            "replay": replay.trace(test),
            "independent": independent.measure(external),
        }

    def load(mode: str, source: Path, _: Path) -> str:
        assert mode == "full" and source == run
        requests.append(source)
        return "selected"

    inputs = [
        f"datasets/{cohort}/{part}/manifest.json"
        for cohort in ("independent", "challenge")
        for part in ("teacher-labels", "onsets", "raw", "full")
    ]
    monkeypatch.setattr(finalist, "baseline_inputs", lambda _: inputs)
    monkeypatch.setattr(finalist, "measure", measure)
    monkeypatch.setattr(compressed, "load_winner", load)
    monkeypatch.setattr(training_run, "require_devices", lambda *a: None)
    result = all_eval.score(tmp_path, "run_1", _REVISION)
    assert result == all_eval.score(tmp_path, "run_1", _REVISION)
    assert requests == [run]
    paired = paired_external.compare(tmp_path, "E", _NAME)
    assert paired["argmax"]["respond_exact"]["wins"] == 36
    timing = cue_timing.measure(tmp_path, "challenge", ["B", _NAME])
    assert timing["scores"]["B"] == timing["scores"][_NAME]
    assert json_io.digest_file(base) == before
    with pytest.raises(ValueError, match="inputs changed"):
        all_eval.score(tmp_path, "run_1", "b" * 40)
    trace = tmp_path / "evaluations/full-all/run_1/challenge.npz"
    trace.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        paired_external.compare(tmp_path, "E", _NAME)
    with pytest.raises(ValueError, match="SHA-256"):
        all_eval.score(tmp_path, "run_1", _REVISION)


def test_reject_run_alias(tmp_path: Path) -> None:
    """Reject path components before accessing the filesystem."""
    with pytest.raises(ValueError, match="run name"):
        all_eval.score(tmp_path, "../full-sft", _REVISION)


@pytest.mark.parametrize("steps,context", [(31, 8), (32, 7)])
def test_reject_window(tmp_path: Path, steps: int, context: int) -> None:
    """Reject different training windows before loading model weights."""
    trace = cue_test.sample(tmp_path, "challenge")
    _prepare(tmp_path, trace, steps=steps, context=context)
    with pytest.raises(ValueError, match="32 scoring steps"):
        all_eval.score(tmp_path, "run_1", _REVISION)


@pytest.mark.parametrize(
    "path",
    [
        "evaluations/adapted-test.npz",
        "evaluations/adapted-test.json",
        "checkpoints/step-00000042/manifest.json",
    ],
)
def test_reject_native_swap(tmp_path: Path, path: str) -> None:
    """An edited test artifact or selected checkpoint invalidates the pair."""
    trace = cue_test.sample(tmp_path, "challenge")
    run = _prepare(tmp_path, trace)
    (run / path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Native test receipt"):
        all_eval.score(tmp_path, "run_1", _REVISION)
