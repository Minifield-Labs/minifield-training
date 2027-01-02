"""Screen the independent benchmark for reused training frames."""

import argparse
from concurrent import futures
import hashlib
import itertools
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from examples.skycua import corpus
from examples.skycua import images
from examples.skycua import screenspot
from examples.skycua import stage
from minifield_training.artifacts import files


def signature(pixels: images.Pixels) -> tuple[str, NDArray[np.float32]]:
    """Compare exact model pixels and coarse color layout separately."""
    rgb = Image.fromarray(pixels)
    thumbnail = rgb.resize((16, 16), Image.Resampling.BOX)
    return hashlib.sha256(pixels).hexdigest(), np.asarray(
        thumbnail, np.float32
    ).reshape(-1)


def nearest(
    query: NDArray[np.float32], block: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Minimum RGB root mean square distance to this training block."""
    total = np.square(query).sum(axis=1)[:, None] + np.square(block).sum(axis=1)
    squared = np.maximum(total - 2 * (query @ block.T), 0)
    return np.asarray(np.sqrt(squared.min(axis=1) / query.shape[1]), np.float32)


def audit(root: Path, workers: int) -> dict[str, object]:
    """Fingerprint each unique admitted training image once on the CPU."""
    data = root / "data"
    train = {
        item.image: item.width < item.height
        for rows in corpus.read(data).train.values()
        for item in rows
    }
    targets = {}
    spot = root / "screenspot"
    with screenspot.open_archive(spot) as archive:
        items = screenspot.questions(spot, archive)
        print(
            "ANNOTATIONS",
            len(items),
            "clipped",
            sum(t.clipped for t in items),
            flush=True,
        )
        for item in items:
            record = item.record
            if record.image not in targets:
                size = (
                    (512, 768) if record.width < record.height else (768, 512)
                )
                rgb = screenspot.load_image(archive, item.filename)
                targets[record.image] = signature(images.resize(rgb, size))

    query = np.stack([small for _, small in targets.values()])
    best = np.full(len(query), np.inf, np.float32)
    observed: set[str] = set()
    with (
        images.Images(data, 512, 768, max_open=256, cache_bytes=0) as reader,
        futures.ThreadPoolExecutor(max_workers=workers) as pool,
    ):

        def fingerprint(image: str) -> tuple[str, NDArray[np.float32]]:
            return signature(reader.load(image, portrait=train[image]))

        count = 0
        for chunk in itertools.batched(sorted(train), 256):
            hashes, vectors = zip(*pool.map(fingerprint, chunk), strict=True)
            observed.update(hashes)
            np.minimum(best, nearest(query, np.stack(vectors)), out=best)
            count += len(chunk)
            if count % 8192 == 0 or count == len(train):
                print("CHECKED", count, len(train), flush=True)
    return {
        "data": stage.DATA_REVISION,
        "revision": screenspot.REVISION,
        "training_images": len(train),
        "frames": {
            image: {
                "same_bytes": image in train,
                "same_pixels": targets[image][0] in observed,
                "thumbnail_rmse": float(distance),
            }
            for image, distance in zip(targets, best, strict=True)
        },
    }


def main() -> None:
    """Write identities and nearest distances without redistributing pixels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.workers <= 16:
        parser.error("Select a new output and 1 to 16 workers")
    files.write_json(args.output, audit(args.root, args.workers))


if __name__ == "__main__":
    main()
