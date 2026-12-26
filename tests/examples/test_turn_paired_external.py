"""Paired external bootstrap with interleaved microphone perspectives."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from examples.turn_detection import compare_runs
from examples.turn_detection import paired_external
from minifield_training.artifacts import files
from minifield_training.core import json_io

_TRUE = [0, 3, 1, 1, 7, 0, 4]
_EARLY = [3, 1, 1, 7, 0, 0, 3]


def publish_finalist(root: Path, folder: Path) -> None:
    """Add tiny stand-ins for files beside a synthetic external trace."""
    variant = folder.name
    selection = folder.parent / "selection.json"
    files.write_json(selection, {"selected": "conv64"})
    inputs = [
        selection.relative_to(root).as_posix(),
        "checkpoints/tuning/conv64/adapter/config.json",
        "teacher-labels/manifest.json",
        "evaluations/comparison/B/metrics.json",
        "evaluations/challenge/B/metrics.json",
        *(
            f"datasets/{source}/{part}/manifest.json"
            for source in ("independent", "challenge")
            for part in ("raw", "onsets", "teacher-labels", "full")
        ),
    ]
    traces = ["independent", "challenge"]
    if variant == "native":
        traces.append("test")
    else:
        packed = "checkpoints/tuning/finalist/precision"
        inputs.append(packed + "/selection.json")
        for key in (
            "model/manifest.json",
            "summary.json",
            "evaluations/test.npz",
        ):
            inputs.append(f"{packed}/{variant}/{key}")
        if variant == "bf16":
            inputs.append(f"{packed}/{variant}/evaluations/merge.json")
    outputs = ["metrics.json"] + [
        f"{key}.{ext}" for key in traces for ext in ("json", "npz")
    ]
    for path in [
        *(root / key for key in inputs),
        *(folder / key for key in outputs),
    ]:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"{}")
    files.write_json(
        folder / "receipt.json",
        {
            "inputs": {key: json_io.digest_file(root / key) for key in inputs},
            "files": {
                key: json_io.digest_file(folder / key) for key in outputs
            },
        },
    )


def fixtures(root: Path, *, mismatch: bool = False) -> None:
    """Create two external traces for all 36 synthetic recording pairs."""
    keys = [
        f"{source}-{i:024x}"
        for i, source in enumerate(["turn", "v2", "processed"] * 12)
    ]
    names = keys + [k + "--1" for k in keys]
    eye = np.eye(8, dtype=np.float32)
    targets = root / "datasets/independent/teacher-labels"
    (targets / "test").mkdir(parents=True)
    inventory = {}
    for name in names:
        key = "test/" + name + ".npz"
        np.savez(targets / key, logits=eye[_TRUE], decoded=np.asarray(_EARLY))
        inventory[key] = json_io.digest_file(targets / key)
    files.write_json(targets / "manifest.json", inventory)
    manifest = json_io.digest_file(targets / "manifest.json")
    for finalist in (False, True):
        folder = (
            root / "evaluations/tuning/finalist/native"
            if finalist
            else root / "evaluations/comparison/E"
        )
        folder.mkdir(parents=True)
        path = folder / ("independent.npz" if finalist else "external.npz")
        prediction = _TRUE * 72 if finalist else _EARLY * 54 + _TRUE * 18
        truth = eye[_TRUE * 72]
        if mismatch and finalist:
            truth[0, 0] += 1
        np.savez(
            path,
            sessions=np.asarray(names),
            playing=np.tile([True, True, False, False, False, True, True], 72),
            labels=np.full(504, -1),
            offsets=np.arange(73) * 7,
            teacher_logits=truth,
            student_logits=eye[prediction],
        )
        digest = json_io.digest_file(path)
        if finalist:
            publish_finalist(root, folder)
        else:
            _, descriptor, _ = compare_runs.inputs(root, "E")
            descriptor.parent.mkdir(parents=True)
            files.write_json(descriptor, {})
            files.write_json(
                folder / "metrics.json",
                {
                    "source": {
                        "variant": "E",
                        "model": "models/d1-omni",
                        "descriptor": descriptor.relative_to(root).as_posix(),
                        "sha256": json_io.digest_file(descriptor),
                    },
                    "paths": {"external": path.relative_to(root).as_posix()},
                    "sha256": {"external": digest},
                    "decoded_trace_sha256": digest,
                    "decoded_manifest_sha256": manifest,
                    "independent_decoded": {},
                },
            )


def test_paired_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check matched shifts, unsupported states, uncertainty and rate signs."""
    fixtures(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "paired_external",
            "--root",
            str(tmp_path),
            "--pair",
            "E",
            "finalist-native",
            "--save",
        ],
    )
    paired_external.main()
    assert "macro_f1" in capsys.readouterr().out
    path = tmp_path / "evaluations/paired-external/E-to-finalist-native.json"
    result = json.loads(path.read_bytes())
    rows = result["argmax"]
    assert rows["macro_f1"]["support"] == 504
    assert rows["eager_end"]["delta"] is None
    assert rows["acknowledge"]["support"] == 72
    assert rows["acknowledge"]["wins"] == 36
    assert rows["acknowledge"]["delta"] == pytest.approx(0.6)
    assert rows["stop_exact"]["before"] == pytest.approx(36 / 198)
    assert rows["stop_within_one"]["before"] == pytest.approx(144 / 198)
    assert rows["respond_exact"]["delta"] == pytest.approx(0.75)
    assert rows["respond_within_one"]["ties"] == 36
    low, high = rows["respond_exact"]["ci95"]
    assert 0.5 < low < 0.75 < high < 1
    for key in ("stopped_on_ack", "early_responses", "unmatched_stops"):
        rate = rows[key + "_per_hour"]
        assert rate["wins"] == 36
        assert rate["delta"] == pytest.approx(-54 * 11250 / 504)
    assert result["decoded"]["respond_exact"]["losses"] == 36
    assert result == paired_external.compare(tmp_path, "E", "finalist-native")


def test_reject_timeline_and_bytes(tmp_path: Path) -> None:
    """Even changes preserving the teacher argmax invalidate the pair."""
    fixtures(tmp_path, mismatch=True)
    with pytest.raises(ValueError, match="teacher_logits"):
        paired_external.compare(tmp_path, "E", "finalist-native")
    path = tmp_path / "evaluations/tuning/finalist/native/independent.npz"
    control = tmp_path / "evaluations/comparison/E/external.npz"
    path.write_bytes(control.read_bytes())
    with pytest.raises(ValueError, match="SHA-256"):
        paired_external.compare(tmp_path, "E", "finalist-native")


@pytest.mark.parametrize("change", ["selection", "independent", "challenge"])
def test_reject_changed_finalist_inputs(tmp_path: Path, change: str) -> None:
    """Bind the frozen selection and both cohort inventories to the receipt."""
    fixtures(tmp_path)
    folder = tmp_path / "evaluations/tuning/finalist"
    if change == "selection":
        files.write_json(folder / "selection.json", {"selected": "another"})
        reason = "SHA-256 mismatch: .*selection"
    else:
        path = folder / "native/receipt.json"
        receipt = json.loads(path.read_bytes())
        del receipt["inputs"][f"datasets/{change}/full/manifest.json"]
        files.write_json(path, receipt)
        reason = "Missing finalist scoring inputs"
    with pytest.raises(ValueError, match=reason):
        paired_external.compare(tmp_path, "E", "finalist-native")
