"""Synthetic annotation-only ranking and interruption recovery."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from examples.turn_detection import cue_inventory
from examples.turn_detection import extra_corpora as extra

_COMPETITIVE = "Floor-taking Competitive Interruption"
_COOPERATIVE = "Floor-taking Cooperative Interruption"
_SIMILAR = "Floor Taking Competitive Interruption"
_ACK = "Acknowledgement Backchannel"


def _fixture(root: Path) -> None:
    revision = "a" * 40
    turn = {
        "repo": extra.SOURCES["turn"],
        "revision": revision,
        "items": ["sample", "low", "high", "other"],
    }
    probe = json.dumps({"turn": turn}).encode()
    (root / "probe.json").write_bytes(probe)
    digest = hashlib.sha256(b"sample").hexdigest()
    stem = "turn-" + digest[:24]
    sample = {
        "source": "turn",
        "item": "sample",
        "split": "test",
        "session_hash": digest,
        "playing_steps": {stem: 0, stem + "--1": 0},
    }
    raw = {
        "revisions": {"turn": revision},
        "probe_sha256": hashlib.sha256(probe).hexdigest(),
        "evaluation_only": True,
        "reverse": True,
        "sessions": {stem: sample},
        "split_counts": {"test": 1},
    }
    (root / "raw").mkdir()
    (root / "raw/manifest.json").write_bytes(json.dumps(raw).encode())


def test_inventory_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fetch both tracks, drop text and rank only unsampled exact matches."""
    _fixture(tmp_path)
    labels = {
        "sample": [_COOPERATIVE, _ACK],
        "low": [_COMPETITIVE, _SIMILAR],
        "high": [_COMPETITIVE, _COOPERATIVE],
        "other": [_ACK, "Overlap"],
    }
    calls: list[str] = []
    monkeypatch.setattr("time.sleep", lambda _: None)

    def download(filename: str, local_dir: str, **kwargs: str) -> Path:
        assert kwargs["revision"] == "a" * 40
        item, suffix = filename.split("/")
        speaker = ["speaker_1_annotation_a.srt", "speaker_2_annotation_a.srt"]
        kind = labels[item][speaker.index(suffix)]
        calls.append(item)
        if len(calls) == 4:
            raise ConnectionError("private")
        path = Path(local_dir) / filename
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            f"1\n00:00:00,010 --> 00:00:00,800\n[{kind}] transcript",
            encoding="utf-8",
        )
        return path

    api = SimpleNamespace(hf_hub_download=download)
    root = tmp_path / "inventory"
    with pytest.raises(RuntimeError, match="ConnectionError") as error:
        extra.scan_inventory(api, tmp_path)
    assert "private" not in str(error.value)
    assert not (root / "summary.json").exists()
    extra.scan_inventory(api, tmp_path)
    extra.scan_inventory(api, tmp_path)
    assert calls == ["sample"] * 2 + ["low"] * 4 + ["high"] * 2 + ["other"] * 2
    report = json.loads((root / "summary.json").read_bytes())
    assert report["all"]["tasks"] == 4
    assert report["current"]["counts"][_COMPETITIVE] == 0
    assert report["current"]["backchannels"] == 1
    assert report["current"]["interruptions"] == 1
    assert report["remaining"]["interruptions"] == 3
    assert report["remaining"]["counts"][_SIMILAR] == 1
    assert report["related_labels"] == [_SIMILAR]
    assert [r["item"] for r in report["ranking"]] == ["high", "low"]
    assert all(
        b"transcript" not in p.read_bytes() for p in root.rglob("*.json")
    )


@pytest.mark.parametrize("status, attempts", [(403, 1), (503, 1), (429, 4)])
def test_inventory_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int, attempts: int
) -> None:
    """Retry only throttling and redact the final transport error."""
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    def read(_: str) -> list[str]:
        response = httpx.Response(
            status, request=httpx.Request("GET", "https://example.org/private")
        )
        response.raise_for_status()
        return []

    with pytest.raises(RuntimeError, match="HTTPStatusError") as error:
        cue_inventory.scan(tmp_path, {"revision": "a" * 40}, ["a"], {"a"}, read)
    assert "private" not in str(error.value)
    assert error.value.__suppress_context__
    assert sleeps == [0.7] + [300] * (attempts - 1)


def test_inventory_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Respect the service's retry interval before fetching again."""

    class Limited(Exception):
        """Synthetic HTTP throttling error."""

        response = SimpleNamespace(
            status_code=429, headers={"Retry-After": "7"}
        )

    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    def read(_: str) -> list[str]:
        if len(sleeps) == 1:
            raise Limited
        return [_ACK]

    binding = {"revision": "a" * 40}
    cue_inventory.scan(tmp_path, binding, ["a"], {"a"}, read)
    assert sleeps == [0.7, 7, 0.7]
    with pytest.raises(ValueError, match="Mismatched"):
        cue_inventory.scan(tmp_path, {"revision": "b" * 40}, ["a"], {"a"}, read)
