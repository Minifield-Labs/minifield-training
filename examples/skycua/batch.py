"""Pack SkyCUA decision inputs and masked supervision on the host."""

import contextlib

import numpy as np
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from examples.skycua import records
from minifield_training.datasets import fields
from minifield_training.kernels import types


def _copy_span(
    row: records.Record,
    source: fields.Encoding,
    head: int,
    dropped: int,
) -> tuple[int, int]:
    """Align a whole occurrence before removing any middle tokens."""
    if not row.text:
        return -1, -1
    start = row.prompt.find(row.text)
    while start >= 0:
        bounds = [start, start + len(row.text)]
        if row.copy_ranges and not any(
            lo <= start and bounds[1] <= hi for lo, hi in row.copy_ranges
        ):
            start = row.prompt.find(row.text, start + 1)
            continue
        with contextlib.suppress(ValueError):
            first, stop = fields.aligned_span(source, bounds, row.prompt)
            if not dropped or stop <= head:
                return first, stop - 1
            if first >= head + dropped:
                return first - dropped, stop - dropped - 1
        start = row.prompt.find(row.text, start + 1)
    return -1, -1


def window(original: list[int], length: int) -> tuple[list[int], int, int]:
    """Keep both prompt ends and report where the middle was removed."""
    if not original or length < 1:
        raise ValueError("Empty SkyCUA prompt")
    head = round(0.4 * length)
    dropped = max(0, len(original) - length)
    if not dropped:
        return original, head, 0
    return original[:head] + original[head + dropped :], head, dropped


def pack(
    rows: list[records.Record], tokenizer: Tokenizer, length: int
) -> types.HostBatch:
    """Tokenize only visible prompts and return right-padded IDs and labels."""
    if not rows or length < 1:
        raise ValueError("Expected records and a positive prompt budget")
    if tokenizer.padding is not None or tokenizer.truncation is not None:
        raise ValueError("Disable tokenizer padding and truncation before pack")
    encoded = tokenizer.encode_batch(
        [row.prompt for row in rows], add_special_tokens=False
    )
    ids = np.zeros((len(rows), length), dtype=np.int32)
    lengths = np.empty(len(rows), dtype=np.int32)
    span = np.full((len(rows), 2), -1, dtype=np.int32)
    handoff = np.asarray([row.handoff for row in rows], dtype=np.int32)
    for i, (row, tokens) in enumerate(zip(rows, encoded, strict=True)):
        original: list[int] = tokens.ids
        visible, head, dropped = window(original, length)
        lengths[i] = len(visible)
        ids[i, : len(visible)] = visible
        if row.action in records.COPY_ACTIONS:
            special = tuple(bool(v) for v in tokens.special_tokens_mask)
            source = fields.Encoding(
                tuple(original),
                fields.trim_offsets(row.prompt, tuple(tokens.offsets), special),
                special,
            )
            span[i] = _copy_span(row, source, head, dropped)
            if span[i, 0] < 0:
                handoff[i] = 1
    return {
        "ids": ids,
        "lengths": lengths,
        "action": np.asarray([row.action for row in rows], dtype=np.int32),
        "key": np.asarray([row.key for row in rows], dtype=np.int32),
        "direction": np.asarray([row.direction for row in rows], np.int32),
        "amount": np.asarray([row.amount for row in rows], dtype=np.int32),
        "handoff": handoff,
        "flags": np.asarray([row.flags for row in rows], dtype=np.int32),
        "point": np.asarray(
            [row.point or (-1, -1) for row in rows], np.float32
        ),
        "end": np.asarray([row.end or (-1, -1) for row in rows], np.float32),
        "box": np.asarray(
            [row.box or (-1, -1, -1, -1) for row in rows], np.float32
        ),
        "span": span,
    }
