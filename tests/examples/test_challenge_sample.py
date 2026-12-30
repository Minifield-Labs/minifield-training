"""Exercise stratification, exclusion, paired publication and resume offline."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from examples.turn_detection import extra_corpora as extra

_COMP = "Floor-taking Competitive Interruption"
_COOP = "Floor-taking Cooperative Interruption"
_PAIRS = {
    "train": ("a", "b"),
    "train-pair": ("b", "a"),
    "test": ("c", "d"),
    "test-pair": ("d", "c"),
    "overlap": ("c", "e"),
    "competitive": ("f", "g"),
    "cooperative": ("h", "i"),
    "below": ("j", "k"),
}


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _fixture(root: Path) -> tuple[Path, Path]:
    raw = root / "original"
    output = root / "extra"
    raw.mkdir()
    (output / "raw").mkdir(parents=True)
    (output / "inventory").mkdir()
    original = json.dumps({"sessions": {"train": {"speakers": ["a", "b"]}}})
    (raw / "manifest.json").write_bytes(original.encode())
    turn = dict(
        repo=extra.SOURCES["turn"], revision="a" * 40, items=list(_PAIRS)
    )
    probe = json.dumps({"turn": turn})
    (output / "probe.json").write_bytes(probe.encode())
    name = "turn-" + _hash("test")[:24]
    row = {
        "item": "test",
        "split": "test",
        "source": "turn",
        "session_hash": _hash("test"),
        "speakers": [_hash("c"), _hash("d")],
        "playing_steps": {name: 2, name + "--1": 1},
    }
    previous = json.dumps(
        {
            "probe_sha256": _hash(probe),
            "excluded_sha256": _hash(original),
            "revisions": {"turn": "a" * 40},
            "reverse": True,
            "evaluation_only": True,
            "split_counts": {"test": 1},
            "sessions": {name: row},
        }
    )
    (output / "raw/manifest.json").write_bytes(previous.encode())
    report = {
        "format": "minifield.turn-cues/1",
        "revision": "a" * 40,
        "raw_sha256": _hash(previous),
        "probe_sha256": _hash(probe),
        "ranking": [
            {
                "item": key,
                "competitive": 0 if key in ("below", "cooperative") else 4,
                "cooperative": 8 if key == "cooperative" else 0,
            }
            for key in _PAIRS
            if key != "test"
        ],
    }
    (output / "inventory/summary.json").write_bytes(json.dumps(report).encode())
    return output, raw


def test_challenge_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Freeze the sample before audio and use both tracks once per pair."""
    output, raw = _fixture(tmp_path)
    root = tmp_path / "challenge"
    calls: list[str] = []
    monkeypatch.setattr("time.sleep", lambda _: None)

    def download(filename: str, local_dir: str, **_: str) -> Path:
        path = Path(local_dir) / filename
        path.parent.mkdir(exist_ok=True)
        item, suffix = filename.split("/")
        first, second = _PAIRS[item]
        if suffix == "metadata.json":
            meta = dict(
                task_id=item,
                speaker_1_actor_id=first,
                speaker_2_actor_id=second,
            )
            path.write_bytes(json.dumps(meta).encode())
        else:
            assert (root / "selection.json").exists()
            calls.append(item)
            if len(calls) == 5:
                raise ConnectionError
            kind = _COMP if item == "competitive" else _COOP
            early = f"1\n00:00:00,000 --> 00:00:00,300\n[{kind}] private"
            late = f"00:00:00,500 --> 00:00:00,600\n[{kind}]"
            total = 2 if item == "competitive" else 4
            cues = [early, "2\n00:00:00,500 --> 00:00:00,600\n[Overlap]"]
            cues.extend(f"{n + 3}\n{late}" for n in range(total - 1))
            path.write_bytes("\n\n".join(cues).encode())
        return path

    def decode(*args: object) -> tuple[np.typing.NDArray[np.float32], int]:
        del args
        return np.full((48000, 1), 0.1, np.float32), 48000

    monkeypatch.setattr(extra, "_read_audio", decode)
    api = SimpleNamespace(hf_hub_download=download)
    with pytest.raises(ConnectionError):
        extra.challenge(api, None, output, raw, 1, 43)
    assert not (root / "raw").exists()
    extra.challenge(api, None, output, raw, 1, 43)
    extra.challenge(api, None, output, raw, 1, 43)
    assert calls == ["competitive"] * 4 + ["cooperative"] * 5
    payload = (root / "raw/manifest.json").read_bytes()
    assert b"private" not in payload
    manifest = json.loads(payload)
    assert manifest["evaluation_only"] and manifest["reverse"]
    assert manifest["challenge"]["unique_speakers"] == 4
    assert manifest["challenge"]["prior_speakers"] == 0
    groups = manifest["challenge"]["strata"]
    assert groups["competitive"]["items"] == ["competitive"]
    assert groups["cooperative"]["items"] == ["cooperative"]
    assert groups["competitive"]["excluded"] == {
        "train": "session",
        "train-pair": "prior_pair",
        "test-pair": "prior_pair",
    }
    assert groups["cooperative"]["cues"][_COOP] == 8
    assert groups["competitive"]["eligible"][_COMP] == 2
    assert len(extra.onsets(root, verify_raw=True)) == 4
    with pytest.raises(ValueError, match="selection changed"):
        extra.challenge(api, None, output, raw, 1, 44)


@pytest.mark.parametrize("field", ["probe_sha256", "raw_sha256", "revision"])
def test_wrong_pin(tmp_path: Path, field: str) -> None:
    """Reject stale summaries before touching the transport."""
    output, raw = _fixture(tmp_path)
    path = output / "inventory/summary.json"
    report = json.loads(path.read_bytes())
    report[field] = "bad"
    path.write_bytes(json.dumps(report).encode())
    with pytest.raises(ValueError, match="Invalid challenge"):
        extra.challenge(None, None, output, raw, 1, 43)
