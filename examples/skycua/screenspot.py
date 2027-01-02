"""Read and score ScreenSpot-v2 with either D1 decision interface."""

import collections
from collections.abc import Callable
import dataclasses
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
from PIL import Image

from examples.skycua import metrics
from examples.skycua import records
from examples.skycua import schedule
from examples.skycua import stage
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.kernels import types

REVISION = "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c"
_INDEX = {
    "desktop": (
        "96f494e0b28eead9187c67794b02bde63350b9cb753acc5fc0384fa77c7182a4"
    ),
    "mobile": (
        "fdd1595b64179e31407eed5929fa12e80adc6ba2ee372a3802d36da379ea1825"
    ),
    "web": "3e89e245d69f56a8e8f430917dc02f95b6fc36f8c8f2836c2cafe4dad10e823d",
}
_ARCHIVE = "750555b8b06e3898634c610cd904600feb7ec7ca530e625a00c1416a73d829ee"


@dataclasses.dataclass(frozen=True)
class Item:
    """One native coordinate box and the corresponding model request."""

    filename: str
    platform: str
    kind: str
    record: records.Record
    clipped: bool


def admit(
    row: dict[str, Any], platform: str, image: str, size: tuple[int, int]
) -> Item:
    """Use the benchmark's xywh default and the native frame dimensions."""
    width, height = size
    left, top, right, bottom = map(float, row["bbox"])
    fmt = row.get("bbox_format", "xywh")
    if fmt == "xywh":
        right += left
        bottom += top
    elif fmt != "xyxy":
        raise ValueError("Unsupported ScreenSpot box")
    clipped = right > width or bottom > height
    right, bottom = min(right, width), min(bottom, height)
    if not (0 <= left < right and 0 <= top < bottom):
        raise ValueError("Box outside the native frame")
    if platform not in _INDEX or row["data_type"] not in ("text", "icon"):
        raise ValueError("Unexpected ScreenSpot group")
    box = (left / width, top / height, right / width, bottom / height)
    location = "media://" + image
    record = records.parse(
        "grounding",
        {
            "grounding": True,
            "platform": platform,
            "instruction": row["instruction"],
            "image_sha256": image,
            "image_path": location,
            "image_paths": [location],
            "image_size": list(size),
            "bbox_norm": list(box),
            "action": {
                "kind": "click",
                "x": 999 * (box[0] + box[2]) / 2,
                "y": 999 * (box[1] + box[3]) / 2,
            },
        },
    )
    return Item(
        row["img_filename"], platform, row["data_type"], record, clipped
    )


def open_archive(root: Path) -> zipfile.ZipFile:
    """Verify the pinned set of screenshots before decoding any image."""
    path = files.contained_file(root, "screenspotv2_image.zip")
    if json_io.digest_file(path) != _ARCHIVE:
        raise ValueError("Wrong ScreenSpot archive")
    return zipfile.ZipFile(path)


def _encoded(archive: zipfile.ZipFile, name: str) -> bytes:
    info = archive.getinfo("screenspotv2_image/" + name)
    if not 0 < info.file_size <= 256 << 20:
        raise ValueError("Unexpected ScreenSpot image size")
    return archive.read(info)


def load_image(archive: zipfile.ZipFile, name: str) -> Image.Image:
    """Read the frame without extracting the archive."""
    with Image.open(io.BytesIO(_encoded(archive, name))) as source:
        return source.convert("RGB")


def questions(root: Path, archive: zipfile.ZipFile) -> list[Item]:
    """Return the published desktop, mobile and web rows in file order."""
    index = {}
    result = []
    for platform, digest in _INDEX.items():
        path = files.contained_file(root, f"screenspot_{platform}_v2.json")
        if json_io.digest_file(path) != digest:
            raise ValueError("Wrong ScreenSpot annotations")
        for row in json.loads(path.read_bytes()):
            name = row["img_filename"]
            if name not in index:
                data = _encoded(archive, name)
                with Image.open(io.BytesIO(data)) as source:
                    index[name] = hashlib.sha256(data).hexdigest(), source.size
            result.append(admit(row, platform, *index[name]))
    if len(result) != 1272:
        raise ValueError("Missing ScreenSpot rows")
    return result


def outcome(item: Item, action: int, x: float, y: float) -> str:
    """Use the same normalized distance bands at every input size."""
    box = item.record.box
    if box is None or not np.isfinite([x, y]).all():
        raise ValueError("Missing box or nonfinite point")
    if action != records.ACTIONS.index("click"):
        return "other"
    dx = max(box[0] - x, 0, x - box[2])
    dy = max(box[1] - y, 0, y - box[3])
    gap = math.hypot(dx, dy)
    if gap == 0:
        return "hit"
    if gap <= metrics.POINT_TOLERANCE:
        return "edge"
    return "near" if gap <= 0.1 else "far"


def groups(item: Item, frame: dict[str, Any]) -> list[str]:
    """Retain the published set and report sensitivity to similar frames."""
    names = ["all", item.platform, item.kind, item.platform + "/" + item.kind]
    if item.clipped:
        names.append("clipped")
    if not frame["same_bytes"] and not frame["same_pixels"]:
        names.append("no_exact")
        if frame["thumbnail_rmse"] > 5:
            names.append("distinct")
    return names


def evaluate(
    infer: Callable[[zipfile.ZipFile, list[Item]], types.HostBatch],
    batch_size: int,
    root: Path,
    overlap: dict[str, Any],
) -> dict[str, Any]:
    """Return aggregate and per-screen counts in benchmark order."""
    if (
        overlap["data"] != stage.DATA_REVISION
        or overlap["revision"] != REVISION
    ):
        raise ValueError("Mismatched overlap report")
    counts = collections.Counter[str]()
    successes = collections.Counter[str]()
    outcomes = {kind: collections.Counter[str]() for kind in ("text", "icon")}
    clusters = metrics.Screens()
    with open_archive(root) as archive:
        tasks = questions(root, archive)
        by_record = {id(t.record): t for t in tasks}
        for step in schedule.batches(
            "grounding", [t.record for t in tasks], batch_size
        ):
            rows = [by_record[id(r)] for r in step.rows]
            pred = infer(archive, rows)
            hits = []
            for i, item in enumerate(rows[: step.valid]):
                x, y = map(float, pred["point"][i])
                result = outcome(item, int(pred["action"][i]), x, y)
                outcomes[item.kind][result] += 1
                ok = result == "hit"
                hits.append(ok)
                tags = groups(item, overlap["frames"][item.record.image])
                counts.update(tags)
                if ok:
                    successes.update(tags)
            clusters.update(step.rows[: step.valid], np.array(hits, np.bool_))
    if counts["all"] != len(tasks):
        raise ValueError("Dropped benchmark items")
    return {
        "screens": clusters.result(),
        "outcomes": outcomes,
        "scores": {k: [successes[k], n] for k, n in counts.items()},
    }
