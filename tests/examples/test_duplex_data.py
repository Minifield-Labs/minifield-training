"""Offline checks for public duplex benchmark admission and audio timing."""

import hashlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock
import zipfile

import numpy as np
import pytest

from examples.turn_detection import duplex_data


def test_paired_playback(tmp_path: Path) -> None:
    """Use annotation times for both clips and round playback up to a step."""
    folder = tmp_path / "v1.5/user_interruption/a"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_bytes(b'{"timestamps":[1.1,1.2]}')
    wave = np.ones(19200, np.float32)
    sound = mock.Mock()
    sound.read.return_value = (wave, 16000)
    sound.info.side_effect = lambda p: SimpleNamespace(
        duration=0.1 if p.name == "context.wav" else 1.2
    )

    def listing(path: Path, pattern: str) -> list[Path]:
        if path.name == "icc_backchannel":
            return [path / str(i) / pattern for i in range(55)]
        return [folder / pattern] if path == folder.parent else []

    with (
        mock.patch.dict(sys.modules, soundfile=sound),
        mock.patch.object(
            duplex_data,
            "_CLIPS",
            {"icc_backchannel": 55, "user_interruption": 2},
        ),
        mock.patch.object(Path, "rglob", listing),
    ):
        clean, event, control, *_ = duplex_data.cases(tmp_path, available=True)
        assert clean.clean and not event.clean
        assert clean.event == event.event == (1.1, 1.2)
        assert clean.path == folder / "clean_input.wav"
        pcm, flags = duplex_data.inputs(clean)
        np.testing.assert_array_equal(flags, [False, False, False, True])
        np.testing.assert_array_equal(pcm, np.pad(wave, (0, 1520)))
        assert control.context is None and control.event is None
        sound.read.return_value = (np.zeros(2561, np.float32), 8000)
        pcm, flags = duplex_data.inputs(control)
        assert pcm.shape == (10480,) and pcm.dtype == np.float32
        np.testing.assert_array_equal(flags, [False, False])


def test_archive_traversal(tmp_path: Path) -> None:
    """Reject a traversal member even when the archive digest matches."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as container:
        container.writestr("../../../outside.wav", b"bad")
    data = archive.getvalue()
    drive = mock.Mock()
    name = "v1.0/icc_backchannel.zip"
    drive.download_folder.return_value = [SimpleNamespace(path=name, id="1")]
    drive.download.side_effect = lambda **k: Path(k["output"]).write_bytes(data)
    with (
        mock.patch.dict(sys.modules, gdown=drive),
        mock.patch.object(
            duplex_data, "_SHA256", {name: hashlib.sha256(data).hexdigest()}
        ),
        pytest.raises(ValueError, match="Invalid artifact path"),
    ):
        duplex_data.download(tmp_path / "public")
    assert not list(tmp_path.iterdir())


def test_local_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve the ZIP and reject changed bytes before publishing clips."""
    name = "v1.0/icc_backchannel.zip"
    source = tmp_path / name
    source.parent.mkdir()
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("./sample/input.wav", b"test")
    original = source.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    monkeypatch.setattr(duplex_data, "_SHA256", {name: digest})
    monkeypatch.setattr(duplex_data, "_CLIPS", {"icc_backchannel": 1})
    sound = mock.Mock()
    sound.info.return_value = SimpleNamespace(duration=1.0)
    monkeypatch.setitem(sys.modules, "soundfile", sound)
    target = tmp_path / "bench"
    duplex_data.from_archives(target, tmp_path)
    clip = target / "v1.0/icc_backchannel/sample/input.wav"
    assert clip.read_bytes() == b"test"
    assert source.read_bytes() == original
    source.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        duplex_data.from_archives(tmp_path / "bad", tmp_path)
    assert not (tmp_path / "bad").exists()
