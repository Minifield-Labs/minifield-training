"""Stage pinned SkyCUA labels, ZIP shards and d1 weights on a training VM."""

import argparse
from concurrent import futures
import functools
import hashlib
from http import client
from pathlib import Path
import time
from urllib import request

from minifield_training.artifacts import files
from minifield_training.models.d1_omni import pretrained

DATA_REVISION = "947aec8c8a281b99d400b338896d17f8aff143b2"
_DATA = f"datasets/Accio-Lab/SkyCUA-Data/resolve/{DATA_REVISION}"
_BASE = pretrained.BASE
_MODEL = f"{_BASE.model_id}/resolve/{_BASE.revision}"
_SUMS = files.FileEntry(
    "data/SHA256SUMS",
    "3cde7937aed77f3796ed7ba8628ed321e7b509c5bd921f16a5e7173cd3cbdf01",
)
_WEIGHTS = {
    "model.safetensors": _BASE.weights_sha256,
    "tokenizer.json": _BASE.tokenizer_sha256,
    "config.json": _BASE.config_sha256,
    "tokenizer_config.json": (
        "3cff70d801d7c2086ffa2979046051b2727f160acb2eaeb3a77512be41c6a29e"
    ),
    "processor_config.json": (
        "2288d34b7c0579593258b1c083de4ab8328a842fdb0190977363e573dbdcd0e5"
    ),
}
_LABELS = [
    f"{phase}/{split}.jsonl"
    for phase in ("grounding", "action", "handoff", "collaboration")
    for split in ("train", "validation")
] + ["collaboration/compile.jsonl"]


def _retrieve(url: str, path: Path, digest: str) -> None:
    hasher = hashlib.sha256()
    with (
        request.urlopen(url, timeout=120) as response,
        path.open("wb") as stream,
    ):
        while block := response.read(4 * 1024 * 1024):
            hasher.update(block)
            stream.write(block)
    if hasher.hexdigest() != digest:
        raise ValueError("SHA-256 mismatch")


def _fetch(root: Path, entry: files.FileEntry) -> None:
    group, name = entry.path.split("/", 1)
    repo = _MODEL if group == "model" else _DATA
    path = root / files.relative_path(entry.path)
    for folder in path.relative_to(root).parents:
        if (root / folder).is_symlink():
            raise ValueError(f"Symlink in staging path: {entry.path}")
    if path.exists() or path.is_symlink():
        files.verify(root, [entry])
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/{name}"
    for attempt in range(6):
        try:
            with files.staged_file(path) as staged:
                _retrieve(
                    f"{url}?download=true&try={attempt}", staged, entry.sha256
                )
            return
        except (OSError, client.HTTPException, ValueError) as exc:
            reason = type(exc).__name__
            if attempt == 5:
                raise RuntimeError(f"{entry.path}: {reason}") from None
            print("RETRY", entry.path, reason, flush=True)
            time.sleep(2**attempt)


def model_entries() -> list[files.FileEntry]:
    """Return the pinned model files used by both training and prediction."""
    return [
        files.FileEntry(f"model/{name}", digest)
        for name, digest in _WEIGHTS.items()
    ]


def download(root: Path, workers: int = 8, limit_shards: int = 256) -> None:
    """Fetch exact inputs, leaving verified files reusable across restarts."""
    if not 1 <= workers <= 32 or not 0 <= limit_shards <= 256:
        raise ValueError("Expected 1 to 32 workers and 0 to 256 shards")
    fetch = functools.partial(_fetch, root)
    fetch(_SUMS)
    lines = (root / _SUMS.path).read_text(encoding="ascii").splitlines()
    hashes = {name: digest for digest, name in map(str.split, lines)}
    entries = model_entries()
    entries.extend(
        files.FileEntry(f"data/{name}", hashes[name]) for name in _LABELS
    )
    first = min(16, limit_shards)
    ready = len(entries) + first
    for index in range(limit_shards):
        name = f"media/{index:02x}.zip"
        entries.append(files.FileEntry(f"data/{name}", hashes[name]))
    pool = futures.ThreadPoolExecutor(max_workers=workers)
    try:
        for count, _ in enumerate(pool.map(fetch, entries), 1):
            if count == ready:
                print(f"READY shards={first}", flush=True)
            if count <= ready or count % 16 == 0:
                print("VERIFIED", count, "of", len(entries), flush=True)
    finally:
        pool.shutdown(cancel_futures=True)
    print(f"COMPLETE shards={limit_shards}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit-shards", type=int, default=256)
    selection.add_argument("--model-only", action="store_true")
    args = parser.parse_args()
    if args.model_only:
        for model_file in model_entries():
            _fetch(args.root, model_file)
        print("VERIFIED model")
    else:
        download(args.root, args.workers, args.limit_shards)
