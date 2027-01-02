"""Read verified SkyCUA screenshots without extracting their ZIP shards."""

import collections
import hashlib
import io
from pathlib import Path
import re
import threading
from typing import IO
import zipfile

import numpy as np
import numpy.typing as npt
from PIL import Image

from minifield_training.artifacts import files

type Pixels = npt.NDArray[np.uint8]


def resize(source: Image.Image, size: tuple[int, int]) -> Pixels:
    """Use the same RGB conversion and bicubic filter for each observation."""
    rgb = source if source.mode == "RGB" else source.convert("RGB")
    return np.asarray(
        rgb.resize(size, Image.Resampling.BICUBIC), dtype=np.uint8
    )


def canvas(source: Image.Image, landscape: tuple[int, int]) -> Pixels:
    """Use the transposed dimensions for portrait screenshots."""
    return resize(
        source, landscape[::-1] if source.width < source.height else landscape
    )


class Images:
    """Share a bounded archive and resized-image cache across batch threads."""

    def __init__(
        self,
        root: Path,
        height: int,
        width: int,
        *,
        cache_bytes: int = 128 << 20,
        max_open: int = 128,
    ) -> None:
        if min(height, width, max_open) < 1 or cache_bytes < 0:
            raise ValueError("Invalid screen or cache dimensions")
        self._root = root
        self._size = (width, height)
        self._capacity = cache_bytes // (3 * height * width)
        self._limit = max_open
        self._images: collections.OrderedDict[tuple[str, bool], Pixels] = (
            collections.OrderedDict()
        )
        self._shards: collections.OrderedDict[str, zipfile.ZipFile] = (
            collections.OrderedDict()
        )
        self._lock = threading.Lock()
        self._closed = False

    def __enter__(self) -> "Images":
        if self._closed:
            raise ValueError("Image reader closed")
        return self

    def __exit__(self, *exc_info: object) -> None:
        with self._lock:
            self._closed = True
            self._images.clear()
            for archive in self._shards.values():
                archive.close()
            self._shards.clear()

    def _open(self, image: str) -> IO[bytes]:
        """Open under the lock. The member remains valid after ZIP eviction."""
        key = image[:2]
        if key in self._shards:
            self._shards.move_to_end(key)
        else:
            path = files.contained_file(self._root, f"media/{key}.zip")
            if len(self._shards) == self._limit:
                _, old = self._shards.popitem(last=False)
                old.close()
            self._shards[key] = zipfile.ZipFile(path)
        archive = self._shards[key]
        info = archive.getinfo(image)
        if info.file_size > 256 << 20:
            raise ValueError(f"Oversized screenshot: {image}")
        return archive.open(info)

    def load(self, image: str, *, portrait: bool = False) -> Pixels:
        """Return an immutable uint8 [height, width, 3] array for a bare SHA."""
        if not re.fullmatch("[0-9a-f]{64}", image):
            raise ValueError("Expected a lowercase screenshot SHA-256")
        key = (image, portrait)
        with self._lock:
            if self._closed:
                raise ValueError("Image reader closed")
            if key in self._images:
                self._images.move_to_end(key)
                return self._images[key]
            member = self._open(image)
        with member:
            encoded = member.read()
        if hashlib.sha256(encoded).hexdigest() != image:
            raise ValueError(f"Screenshot SHA-256 mismatch: {image}")
        with Image.open(io.BytesIO(encoded)) as source:
            width, height = self._size
            pixels = resize(source, (height, width) if portrait else self._size)
        pixels.setflags(write=False)
        with self._lock:
            if self._capacity and not self._closed:
                self._images[key] = pixels
                if len(self._images) > self._capacity:
                    self._images.popitem(last=False)
        return pixels
