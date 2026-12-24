"""Check causal deadlines and paired clusters on short synthetic timelines."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from examples.turn_detection import cue_inventory
from examples.turn_detection import cue_timing
from minifield_training.artifacts import files
from minifield_training.core import json_io
from tests.examples import test_turn_paired_external as paired_test


def test_first_event_only() -> None:
    """Preserve wrong calls, clip on playback gaps and never reuse a call."""
    states = np.array([1, 3, 4, 4, 0, 3, 4, 0, 4])
    target = np.array([4, -1, -1, 4, -1, -1, 4, 3, -1])
    playing = np.ones(9, bool)
    playing[4] = False
    calls, _, frames, truncated = cue_timing.match(states, target, playing)
    assert calls.tolist() == [
        [0, 3, 3, 3, 3],
        [0, 0, 0, 0, 0],
        [4, 4, 4, 4, 4],
        [0, 4, 4, 4, 4],
    ]
    assert truncated.all()
    assert frames[1].tolist() == [4, 0, 3, 4, 0]
    assert frames[3].tolist() == [0, 4, -1, -1, -1]


def test_next_cue_and_rotations() -> None:
    """Hand-count all 4 shifts, excluding idle frames from the null."""
    calls, chance, _, _ = cue_timing.match(
        np.array([3, 1, 1, 4, 1, 3]),
        np.array([-1, 4, 4, -1, -1, -1]),
        np.array([False, True, True, True, True, False]),
    )
    assert calls.tolist() == [[0] * 5, [0, 4, 4, 4, 4]]
    np.testing.assert_array_equal(
        chance, [[0.25] * 5, [0.25, 0.5, 0.75, 0.75, 0.75]]
    )


def test_playback_reentry() -> None:
    """A held state is eligible again after an intervening idle frame."""
    calls, _, frames, truncated = cue_timing.match(
        np.array([4, 4, 4, 4, 4, 4, 4]),
        np.array([-1, 4, -1, 4, -1, -1, -1]),
        np.array([True, True, False, True, True, True, True]),
    )
    assert frames[:, 0].tolist() == [4, 4]
    assert calls[:, 0].tolist() == [0, 4]
    assert truncated.tolist() == [True, False]


def sample(root: Path, cohort: str) -> Path:
    """Publish a short annotated timeline for either diagnostic cohort."""
    data = root / "datasets" / cohort
    for sub in ("raw", "teacher-labels/test", "onsets"):
        (data / sub).mkdir(parents=True)
    kinds = tuple(cue_inventory.TARGETS)
    names = [f"turn-{i:024x}" for i in range(4)]
    sessions = names + [k + "--1" for k in names]
    rows = {
        name: {"stratum": "competitive" if i < 2 else "cooperative"}
        for i, name in enumerate(names)
    }
    files.write_json(data / "raw/manifest.json", {"sessions": rows})
    cues = {}
    hashes = {}
    raw = np.eye(8, dtype=np.float32)[[1, 3, 1, 1, 1, 4, 4]]
    for i, name in enumerate(sessions):
        cues[name] = {
            "events": [
                {"step": 0, "kind": kinds[i % 2]},
                {"step": 3, "kind": kinds[2]},
                {"step": None, "kind": kinds[3]},
            ]
        }
        key = f"test/{name}.npz"
        path = data / "teacher-labels" / key
        np.savez(path, decoded=np.array([3, 3, 3, 4, 0, 0, 0]), logits=raw)
        hashes[key] = json_io.digest_file(path)
    files.write_json(data / "teacher-labels/manifest.json", hashes)
    files.write_json(data / "onsets/labels.json", cues)
    files.write_json(
        data / "onsets/manifest.json",
        {
            "raw_sha256": json_io.digest_file(data / "raw/manifest.json"),
            "labels_sha256": json_io.digest_file(data / "onsets/labels.json"),
        },
    )
    independent = cohort == "independent"
    folder = "comparison" if independent else "challenge"
    output = root / "evaluations" / folder / "B"
    output.mkdir(parents=True)
    trace = output / ("external.npz" if independent else "test.npz")
    student = np.eye(8, dtype=np.float32)[[4, 3, 0, 1, 1, 1, 4]]
    np.savez(
        trace,
        sessions=np.asarray(sessions),
        offsets=np.arange(9) * 7,
        labels=np.tile([3, -1, -1, 4, -1, -1, -1], 8),
        playing=np.ones(56, bool),
        teacher_logits=np.tile(raw, (8, 1)),
        student_logits=np.tile(student, (8, 1)),
    )
    key = "external" if independent else "test.npz"
    files.write_json(
        output / "metrics.json", {"sha256": {key: json_io.digest_file(trace)}}
    )
    return trace


@pytest.mark.parametrize("cohort", ("independent", "challenge"))
def test_paired_deadlines(tmp_path: Path, cohort: str) -> None:
    """Keep raw and decoded distinct, cluster perspectives and bind digests."""
    path = sample(tmp_path, cohort)
    report = cue_timing.measure(tmp_path, cohort, ["B"])
    assert report["primary_lag"] == 3
    scores = report["scores"]
    assert scores["raw"]["all"]["exact_frame_correct"] == 0
    assert scores["decoded"]["all"]["exact_frame_correct"] == 16
    assert scores["raw"]["all"]["correct"] == [0, 8, 16, 16, 16]
    assert scores["B"]["all"]["wrong_ack"] == [8] * 5
    assert scores["B"]["all"]["correct"] == [0, 0, 0, 8, 8]
    assert scores["B"]["all"]["missing"] == [8, 8, 8, 0, 0]
    pooled = scores["B"]["all"]
    assert pooled["truncated_at_3"] == 8 and pooled["already_active"] == 0
    assert pooled["playback_hours"] == pytest.approx(56 * 0.32 / 3600)
    assert pooled["onsets_per_hour"]["take_turn"] == pytest.approx(
        8 / pooled["playback_hours"]
    )
    assert pooled["onsets_per_hour"]["acknowledge"] == pytest.approx(
        16 / pooled["playback_hours"]
    )
    for name, row in pooled["paired"].items():
        assert row["conversations"] == 4
        assert row["teacher_only"][3] == 8
        assert row["student_only"][3] == 0
        assert row["ci95_at_3"] == [-0.5, -0.5]
        # Each 7-frame stream gives 6/7 expected student hits over its
        # 2 cues versus 7/7 for the raw teacher and 6/7 for decoded.
        expected = -3 / 7 if name == "raw" else -0.5
        assert row["adjusted_delta_at_3"] == pytest.approx(expected)
        assert row["adjusted_ci95_at_3"] == pytest.approx([expected] * 2)
    competitive, _, _, continuer = cue_inventory.TARGETS
    assert scores["B"][competitive]["paired"]["raw"]["ci95_at_3"] is None
    assert scores["B"][continuer]["paired"]["raw"]["delta_at_3"] is None
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        cue_timing.measure(tmp_path, cohort, ["B"])


@pytest.mark.parametrize("cohort", ("independent", "challenge"))
def test_explicit_finalists(
    tmp_path: Path, cohort: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each explicit variant reads its own receipt and preserves all.json."""
    reference = sample(tmp_path, cohort)
    destination = tmp_path / "evaluations/cue-timing" / cohort
    destination.mkdir(parents=True)
    original = destination / "all.json"
    original.write_bytes(b"previous results")
    args = [
        "cue_timing",
        "--root",
        str(tmp_path),
        "--cohort",
        cohort,
        "--variant",
        "B",
    ]
    variants = ["B"]
    base = tmp_path / "evaluations/tuning/finalist"
    for variant in ("native", "bf16", "int4", "qat-int4"):
        folder = base / variant
        folder.mkdir(parents=True)
        shutil.copyfile(reference, folder / f"{cohort}.npz")
        paired_test.publish_finalist(tmp_path, folder)
        variants.append("finalist-" + variant)
        args.extend(["--variant", variants[-1]])
    monkeypatch.setattr(sys, "argv", args)
    cue_timing.main()
    assert original.read_bytes() == b"previous results"
    report = json.loads(
        (destination / ("-".join(sorted(variants)) + ".json")).read_bytes()
    )
    assert set(report["trace_sha256"]) == set(variants)
    for name in variants[1:]:
        assert report["scores"][name] == report["scores"]["B"]
    receipt = base / "bf16/receipt.json"
    recorded = json.loads(receipt.read_bytes())
    del recorded["files"]["challenge.json"]
    files.write_json(receipt, recorded)
    with pytest.raises(ValueError, match="inventory"):
        cue_timing.measure(tmp_path, cohort, ["finalist-bf16"])
