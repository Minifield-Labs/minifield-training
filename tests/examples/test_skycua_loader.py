"""Check ordered image and token batches, bounded read-ahead and closure."""

from collections.abc import Iterator
import contextlib
import dataclasses
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from tokenizers import Tokenizer  # type: ignore[import-untyped]
from tokenizers import models

from examples.skycua import images
from examples.skycua import loader
from examples.skycua import records
from examples.skycua import schedule


def _item(value: int) -> records.Record:
    return records.Record(
        image=str(value) * 64,
        width=20,
        height=10,
        prompt=str(value),
        action=records.ACTIONS.index("click"),
        point=(0.5, 0.5),
        end=None,
        box=None,
        key=-1,
        direction=-1,
        amount=-1,
        text=None,
        flags=(-1, -1, -1),
        handoff=0,
    )


def _reader(height: int, width: int) -> mock.MagicMock:
    reader = mock.MagicMock()
    reader.__enter__.return_value.load.side_effect = lambda key: np.full(
        (height, width, 3), int(key[0]), np.uint8
    )
    return reader


def test_bounded_load(tmp_path: Path) -> None:
    """Read past the consumer without exhausting the schedule on early exit."""
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "1": 1, "2": 2}))
    tall = dataclasses.replace(_item(2), height=40, image="3" * 64)
    steps = schedule.batches("grounding", [_item(2), tall, _item(1)], 2)
    read: list[int] = []

    def source() -> Iterator[schedule.Step]:
        for i in range(100):
            read.append(i)
            yield steps[i % 2]

    readers = [_reader(4, 8), _reader(8, 4)]
    with mock.patch.object(images, "Images", side_effect=readers) as factory:
        batches = loader.stream(source(), tmp_path, tokenizer, 1, 4, 8, 2)
        with contextlib.closing(batches):
            first, last = next(batches), next(batches)
        assert factory.call_args_list == [
            mock.call(tmp_path, 4, 8, max_open=256),
            mock.call(tmp_path, 8, 4, max_open=256),
        ]
    for reader in readers:
        reader.__exit__.assert_called_once()
    assert 2 <= len(read) <= 6
    assert first["pixels"].shape == (2, 4, 8, 3)
    assert first["pixels"].dtype == np.uint8
    assert first["valid"].dtype == np.bool_
    np.testing.assert_array_equal(first["ids"], [[2], [1]])
    np.testing.assert_array_equal(first["pixels"][:, 0, 0, 0], [2, 1])
    np.testing.assert_array_equal(first["valid"], [True, True])
    assert last["pixels"].shape == (2, 8, 4, 3)
    np.testing.assert_array_equal(last["ids"], [[2], [2]])
    np.testing.assert_array_equal(last["pixels"][:, 0, 0, 0], [3, 3])
    np.testing.assert_array_equal(last["valid"], [True, False])


def test_load_error_closes_cache(tmp_path: Path) -> None:
    """Surface a background decoding error and close both image readers."""
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "1": 1}))
    steps = schedule.batches("grounding", [_item(1)], 1)
    readers = [_reader(4, 8), _reader(8, 4)]
    readers[0].__enter__.return_value.load.side_effect = ValueError("bad image")
    with (
        mock.patch.object(images, "Images", side_effect=readers),
        pytest.raises(ValueError, match="bad image"),
    ):
        next(loader.stream(steps, tmp_path, tokenizer, 1, 4, 8, 1))
    for reader in readers:
        reader.__exit__.assert_called_once()
