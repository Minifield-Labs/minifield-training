"""Offline structural checks for the Colab-only evaluation data stage."""

import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
from unittest import mock

import httpx
import numpy as np
import pytest

from examples.turn_detection import extra_corpora as extra

_ENTRY = (
    b"1\r\n00:00:00,001 --> 00:00:00,695\r\n[Reaction Backchannel] private\r\n"
)


def test_srt_labels_only() -> None:
    """Drop transcripts and accept empty cue text and UTF-8 marks."""
    payload = (
        b"\xef\xbb\xbf"
        + _ENTRY
        + b"\r\n2\n00:00:01,100 --> 00:00:03,000\n[Overlap]"
    )
    assert extra.events(payload) == [
        extra.Event(1, 695, "Reaction Backchannel"),
        extra.Event(1100, 3000, "Overlap"),
    ]
    with pytest.raises(ValueError, match="Invalid"):
        extra.events(_ENTRY.replace(b"[", b""))


def test_probe_isolation(tmp_path: Path) -> None:
    """Keep access errors separate and discard transcripts."""
    names = ["record/metadata.json"] + [
        f"record/speaker_{i}_{suffix}"
        for i in (1, 2)
        for suffix in ("annotation_a.srt", "audio.wav")
    ]
    assert extra.inventory(
        "v2", ["data/train/shard-0.tar", "artifacts/train/a.tar"]
    ) == ["data/train/shard-0.tar"]
    with pytest.raises(ValueError, match="No eligible"):
        extra.inventory("turn", names[:-1])

    pin = "928cf987c9f81756850e039d6ceb599fdb1c340f"
    requests: dict[str, str] = {}

    def info(repo_id: str, revision: str) -> SimpleNamespace:
        requests[repo_id] = revision
        if repo_id == extra.SOURCES["processed"]:
            return SimpleNamespace(sha="0" * 40)
        if repo_id != extra.SOURCES["turn"]:
            raise PermissionError("private")
        return SimpleNamespace(
            sha=pin, siblings=[SimpleNamespace(rfilename=n) for n in names]
        )

    def download(filename: str, **kwargs: str) -> Path:
        assert kwargs["revision"] == pin
        path = Path(kwargs["local_dir"]) / filename
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(
            b'{"task_id":"private"}' if path.suffix == ".json" else _ENTRY
        )
        return path

    api = SimpleNamespace(dataset_info=info, hf_hub_download=download)
    extra.probe(api, None, tmp_path)
    report = (tmp_path / "probe.json").read_text(encoding="utf-8")
    assert "private" not in report
    data = json.loads(report)
    assert data["turn"]["schema"]["events"] == {"Reaction Backchannel": 2}
    assert data["v2"] == {"error": "PermissionError"}
    assert data["processed"] == {"error": "ValueError"}
    assert requests == {
        extra.SOURCES["turn"]: pin,
        extra.SOURCES["processed"]: "4317d8e3c84347d38bfe4afda86002c6cb4bad28",
        extra.SOURCES["v2"]: "352cd782f344d3ddc05e248cd6f71e07bca1715e",
    }
    with pytest.raises(ValueError, match="Retry"):
        extra.sample_sources(
            api, None, tmp_path, tmp_path, count=1, seed=43, seconds=None
        )
    requests.clear()
    extra.probe(api, None, tmp_path)
    assert set(requests) == {extra.SOURCES["processed"], extra.SOURCES["v2"]}
    (tmp_path / "raw").mkdir()
    with pytest.raises(ValueError, match="fresh root"):
        extra.probe(api, None, tmp_path)
    assert (tmp_path / "probe.json").read_text(encoding="utf-8") == report


def test_probe_transport_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A network failure leaves only its type in output and on disk."""
    api = mock.Mock()
    api.dataset_info.side_effect = httpx.ReadTimeout("private")
    extra.probe(api, None, tmp_path)
    assert "private" not in capsys.readouterr().out
    assert json.loads((tmp_path / "probe.json").read_bytes()) == {
        source: {"error": "ReadTimeout"} for source in extra.SOURCES
    }


def test_probe_unexpected_failure(tmp_path: Path) -> None:
    """Stop on a client bug without publishing an access failure."""
    api = mock.Mock()
    api.dataset_info.side_effect = TypeError("private")
    with pytest.raises(RuntimeError, match="TypeError") as error:
        extra.probe(api, None, tmp_path)
    assert "private" not in str(error.value)
    assert error.value.__suppress_context__
    assert not (tmp_path / "probe.json").exists()


@pytest.mark.parametrize("stop, expected", [(319, 4), (320, -1), (321, -1)])
def test_sparse_exclusive_end(stop: int, expected: int) -> None:
    """A cue ending at aligned 320 ms leaves the next step untouched."""
    track = [
        extra.Event(0, stop, "Overlap"),
        extra.Event(319, 480, "Acknowledgement Backchannel"),
    ]
    labels, spans = extra.sparse_labels(track, np.ones(2, np.bool_))
    np.testing.assert_array_equal(labels, [-1, expected])
    assert spans[0]["start"] == 319


def test_sparse_events() -> None:
    """Mark one clean, supported playback frame per unambiguous target."""
    track = [
        extra.Event(0, 319, "Floor-taking Competitive Interruption"),
        extra.Event(320, 639, "Floor-taking Cooperative Interruption"),
        extra.Event(641, 720, "Acknowledgement Backchannel"),
        extra.Event(800, 950, "Overlap"),
        extra.Event(960, 1000, "Reaction Backchannel"),
        extra.Event(1290, 1580, "Non-floor Taking Competitive Interruption"),
        extra.Event(1620, 1710, "Continuer Backchannel"),
        extra.Event(1930, 2100, "Acknowledgement Backchannel"),
    ]
    labels, spans = extra.sparse_labels(
        track, np.array([1, 1, 1, 1, 1, 1, 0, 1], np.bool_)
    )
    np.testing.assert_array_equal(labels, [3, 3, -1, -1, -1, 4, -1, -1])
    assert [event["step"] for event in spans] == [0, 1, None, 5, None]


def _reports() -> dict[str, dict[str, object]]:
    return {
        key: {
            "repo": repo,
            "items": ["001" if key == "turn" else "shard.tar"],
            "revision": extra.REVISIONS[key],
            "schema": {},
        }
        for key, repo in extra.SOURCES.items()
    }


@pytest.mark.parametrize("changed", [False, True])
def test_frozen_probe(tmp_path: Path, changed: bool) -> None:
    """Successful reports stay byte-identical, even on a conflicting pin."""
    reports = _reports()
    if changed:
        reports["turn"]["revision"] = "1" * 40
    (tmp_path / "raw").mkdir()
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps(reports), encoding="utf-8")
    if changed:
        with pytest.raises(ValueError, match="pinned turn"):
            extra.probe(None, None, tmp_path)
    else:
        extra.probe(None, None, tmp_path)
    assert probe.read_text(encoding="utf-8") == json.dumps(reports)


def test_paired_external_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sample synthetic shards, reject duplicate pairs and retain test roles."""
    raw = tmp_path / "original"
    raw.mkdir()
    index = {"sessions": {"old": {"speakers": ["A", "B"]}}}
    (raw / "manifest.json").write_text(json.dumps(index), encoding="utf-8")
    (tmp_path / "probe.json").write_text(
        json.dumps(_reports()), encoding="utf-8"
    )

    def download(repo_id: str, filename: str, local_dir: str, **_: str) -> Path:
        path = Path(local_dir) / filename
        path.parent.mkdir(exist_ok=True)
        if filename.endswith("metadata.json"):
            path.write_bytes(
                b'{"speaker_1_actor_id":"C","speaker_2_actor_id":"D",'
                b'"task_id":"001"}'
            )
        elif filename.endswith(".srt"):
            path.write_bytes(
                _ENTRY.replace(b"Reaction", b"Acknowledgement").replace(
                    b"695", b"290"
                )
            )
        elif filename.endswith(".tar"):
            stem = repo_id.split("-")[-1]
            with tarfile.open(path, "w") as shard:
                for key, pair in (
                    ("old", ("E", "F")),
                    ("duplicate", ("B", "A")),
                    (stem, (stem + "L", stem + "R")),
                ):
                    data = {
                        "speakers": [
                            {"channel": i, "speaker_id": person}
                            for i, person in enumerate(pair)
                        ]
                    }
                    for suffix, content in (
                        (".json", json.dumps(data).encode()),
                        (".flac", b"fixture"),
                    ):
                        member = tarfile.TarInfo(key + suffix)
                        member.size = len(content)
                        shard.addfile(member, io.BytesIO(content))
        return path

    def decode(
        lib: object, path: object, channels: int, seconds: int | None
    ) -> tuple[np.typing.NDArray[np.float32], int]:
        del lib, path, seconds
        return np.full((48000, channels), 0.1, np.float32), 48000

    monkeypatch.setattr(extra, "_read_audio", decode)
    api = SimpleNamespace(hf_hub_download=download)
    extra.sample_sources(
        api, None, tmp_path, raw, count=2, seed=43, seconds=None
    )
    target = tmp_path / "raw"
    manifest = json.loads(
        (target / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["source_counts"] == {"v2": 1, "processed": 1, "turn": 1}
    assert manifest["skipped"] == {"session": 2, "pair": 2}
    assert manifest["evaluation_only"]
    paths = list((target / "test").glob("*.npz"))
    assert len(paths) == 6
    extra.realign(api, tmp_path)
    aligned = extra.onsets(tmp_path, verify_raw=True)
    assert len(aligned) == 6
    for path in paths:
        with np.load(path, allow_pickle=False) as row:
            assert row["pcm"].size == 5120 * 3 + 240
            expected = 4 if path.name.startswith("turn-") else -1
            np.testing.assert_array_equal(row["labels"], [expected, -1, -1])
            np.testing.assert_array_equal(
                aligned[path.stem], [expected, -1, -1]
            )


def test_late_backchannel_cannot_reactivate_old_interruption() -> None:
    """Use only the first two steps and prefer the earliest sufficient one."""
    kind = "Floor-taking Competitive Interruption"
    track = [extra.Event(50, 2800, kind)]
    playing = np.array([False, False, False, False, True, True])
    labels, spans = extra.sparse_labels(track, playing)
    assert spans[0]["step"] is None
    np.testing.assert_array_equal(labels, [-1] * len(playing))
    playing[:] = True
    labels, _ = extra.sparse_labels(track, playing)
    np.testing.assert_array_equal(labels, [3, -1, -1, -1, -1, -1])
    labels, _ = extra.sparse_labels([extra.Event(205, 2800, kind)], playing)
    np.testing.assert_array_equal(labels, [-1, 3, -1, -1, -1, -1])


def test_onset_sidecar_preserves_sample(tmp_path: Path) -> None:
    """Only pinned annotation tracks can be fetched for existing recordings."""
    pin = "4" * 40
    report = {
        "turn": {
            "repo": extra.SOURCES["turn"],
            "revision": pin,
            "items": ["task"],
        }
    }
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps(report), encoding="utf-8")
    title = "Floor-taking Competitive Interruption"
    track = f"1\n00:00:00,010 --> 00:00:03,000\n[{title}] private".encode()
    called: list[str] = []

    def download(
        filename: str, revision: str, local_dir: str, **_: str
    ) -> Path:
        assert revision == pin
        called.append(filename)
        path = Path(local_dir) / filename
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(track)
        return path

    source = tmp_path / "raw/test"
    source.mkdir(parents=True)
    hashed = hashlib.sha256(b"task").hexdigest()
    name = "turn-" + hashed[:24]
    paths = (name, name + "--1")
    for stem in paths:
        np.savez(
            source / (stem + ".npz"),
            playing=np.asarray([False, False, False, True]),
            labels=np.asarray([-1, -1, -1, 3], np.int32),
        )
    event = {"start": 10, "stop": 3000, "kind": title, "step": 3}
    record = {
        "split": "test",
        "item": "task",
        "source": "turn",
        "session_hash": hashed,
        "steps": 4,
        "playing_steps": dict.fromkeys(paths, 1),
        "events": dict.fromkeys(paths, [event]),
    }
    manifest = {
        "sessions": {name: record},
        "split_counts": {"test": 1},
        "probe_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
        "revisions": {"turn": pin},
        "evaluation_only": True,
        "reverse": True,
    }
    (tmp_path / "raw/manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    originals = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    api = SimpleNamespace(hf_hub_download=download)
    extra.realign(api, tmp_path)
    extra.realign(api, tmp_path)
    assert called == [f"task/speaker_{i}_annotation_a.srt" for i in (1, 2)]
    assert all(path.read_bytes() == data for path, data in originals.items())
    sidecar = tmp_path / "onsets"
    info = json.loads((sidecar / "manifest.json").read_bytes())
    assert info["class_before"] == {"3": 2, "4": 0}
    assert info["class_after"] == {"3": 0, "4": 0}
    assert info["late_removed"] == info["changed_steps"] == info["dropped"] == 2
    assert b"private" not in (sidecar / "labels.json").read_bytes()
    result = extra.onsets(tmp_path)
    assert set(result) == set(paths)
    for labels in result.values():
        np.testing.assert_array_equal(labels, [-1] * 4)
    (source / (name + ".npz")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Raw recording checksum"):
        extra.onsets(tmp_path, verify_raw=True)
    (sidecar / "labels.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="sidecar checksum"):
        extra.onsets(tmp_path)
