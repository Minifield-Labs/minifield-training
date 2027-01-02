"""Exercise SkyCUA ZIP reads, concurrent eviction and RGB storage."""

from concurrent import futures
import hashlib
import io
from pathlib import Path
from unittest import mock
import zipfile

import numpy as np
from PIL import Image
import pytest

from examples.skycua import images


def _store(root: Path, data: bytes, *, corrupt: bool = False) -> str:
    digest = hashlib.sha256(data).hexdigest()
    path = root / "media" / f"{digest[:2]}.zip"
    path.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as shard:
        shard.writestr(digest, b"bad" if corrupt else data)
    return digest


def test_concurrent_screen_reads(tmp_path: Path) -> None:
    """Evict ZIPs while other threads decode, retaining just one RGB frame."""
    keys = []
    for value in (17, 33, 99, 123):
        buffer = io.BytesIO()
        with Image.new("L", (120, 90), value) as source:
            source.paste(255, (60, 45, 120, 90))
            source.save(buffer, format="PNG")
        keys.append(_store(tmp_path, buffer.getvalue()))
    with images.Images(
        tmp_path, 32, 64, max_open=1, cache_bytes=32 * 64 * 3
    ) as reader:
        with futures.ThreadPoolExecutor(max_workers=4) as pool:
            screens = list(pool.map(reader.load, keys * 4))
        for screen, shade in zip(screens, (17, 33, 99, 123) * 4, strict=True):
            assert screen.shape == (32, 64, 3)
            assert screen.dtype == np.uint8
            assert not screen.flags.writeable
            np.testing.assert_array_equal(screen[0, 0], [shade] * 3)
            np.testing.assert_array_equal(screen[-1, -1], [255] * 3)
            assert shade < screen[16, 32, 0] < 255
        first = reader.load(keys[0])
        assert reader.load(keys[0]) is first
        reader.load(keys[1])
        assert reader.load(keys[0]) is not first
    with pytest.raises(ValueError, match="closed"):
        reader.load(keys[0])


def test_invalid_screen_references(tmp_path: Path) -> None:
    """Check the digest before sending corrupted contents to Pillow."""
    key = _store(tmp_path, b"example", corrupt=True)
    with images.Images(tmp_path, 64, 32, cache_bytes=0) as reader:
        with pytest.raises(ValueError, match="lowercase"):
            reader.load("../" + key)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            reader.load(key)


def test_orientations_share_one_archive(tmp_path: Path) -> None:
    """A nested review holds one ZIP per stream across both orientations."""
    data = io.BytesIO()
    with Image.new("RGB", (4, 8)) as image:
        image.save(data, format="PNG")
    key = _store(tmp_path, data.getvalue())
    with (
        mock.patch.object(zipfile, "ZipFile", wraps=zipfile.ZipFile) as opened,
        images.Images(tmp_path, 32, 64) as train,
        images.Images(tmp_path, 32, 64) as review,
    ):
        for reader in (train, review):
            wide = reader.load(key)
            assert reader.load(key, portrait=True).shape == (64, 32, 3)
            assert reader.load(key) is wide
            assert wide.shape == (32, 64, 3)
        assert opened.call_count == 2
