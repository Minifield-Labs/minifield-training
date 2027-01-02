"""Prefetch ordered SkyCUA steps with a screenshot cache per orientation."""

from collections.abc import Generator, Iterable, Iterator
from concurrent import futures
import contextlib
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from examples.skycua import batch
from examples.skycua import images
from examples.skycua import schedule
from minifield_training.batching import stream as streams
from minifield_training.kernels import types


def stream(
    steps: Iterable[schedule.Step],
    root: Path,
    tokenizer: Tokenizer,
    length: int,
    height: int,
    width: int,
    workers: int,
) -> Generator[types.HostBatch, None, None]:
    """Return one host batch per step. Use contextlib.closing on early exit."""
    with contextlib.ExitStack() as stack:
        landscape = stack.enter_context(
            images.Images(root, height, width, max_open=256)
        )
        portrait = stack.enter_context(
            images.Images(root, width, height, max_open=256)
        )
        pool = futures.ThreadPoolExecutor(max_workers=workers)
        stack.callback(pool.shutdown, cancel_futures=True)

        def prepare() -> (
            Iterator[tuple[types.HostBatch, Iterator[images.Pixels]]]
        ):
            for step in steps:
                if not 0 < step.valid <= len(step.rows):
                    raise ValueError("Invalid SkyCUA row count")
                reader = portrait if step.portrait else landscape
                pending = pool.map(reader.load, (r.image for r in step.rows))
                inputs = batch.pack(step.rows, tokenizer, length)
                inputs["valid"] = np.arange(len(step.rows)) < step.valid
                yield inputs, pending

        queue = streams.Prefetch(prepare(), depth=3)
        stack.callback(queue.close)
        for arrays, pixels in queue:
            arrays["pixels"] = np.stack(list(pixels))
            yield arrays
