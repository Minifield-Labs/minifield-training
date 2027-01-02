"""Check SkyCUA token layout, target masking and exact copy supervision."""

import dataclasses

import numpy as np
from PIL import Image
from tokenizers import Tokenizer  # type: ignore[import-untyped]
from tokenizers import models
from tokenizers import pre_tokenizers
from tokenizers import processors

from examples.skycua import batch
from examples.skycua import learn
from examples.skycua import predict
from examples.skycua import records


def _tokenizer() -> Tokenizer:
    words = ["[PAD]", "[UNK]", "[CLS]", "a", "b", "c", "d", "e", "f", "g"]
    vocab = {word: i for i, word in enumerate(words)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A", special_tokens=[("[CLS]", 2)]
    )
    return tokenizer


def _row(prompt: str, text: str | None) -> records.Record:
    return records.Record(
        image="c" * 64,
        width=100,
        height=60,
        prompt=prompt,
        action=records.ACTIONS.index("type"),
        point=None,
        end=None,
        box=None,
        key=-1,
        direction=-1,
        amount=-1,
        text=text,
        flags=(1, -1, 0),
        handoff=0,
    )


def test_inputs_and_labels() -> None:
    """Only the prompt controls IDs, padding and actual unpadded lengths."""
    typed = _row("a b", "b")
    drag = dataclasses.replace(
        typed,
        action=records.ACTIONS.index("drag"),
        point=(0, 1),
        end=(1, 0),
        box=(0, 0.25, 0.5, 0.75),
        text=None,
        flags=(-1, -1, -1),
    )
    result = batch.pack([typed, drag], _tokenizer(), 4)
    np.testing.assert_array_equal(result["ids"], [[3, 4, 0, 0], [3, 4, 0, 0]])
    np.testing.assert_array_equal(result["lengths"], [2, 2])
    np.testing.assert_array_equal(result["action"], [typed.action, drag.action])
    np.testing.assert_array_equal(result["span"], [[1, 1], [-1, -1]])
    np.testing.assert_array_equal(result["flags"], [[1, -1, 0], [-1, -1, -1]])
    np.testing.assert_array_equal(result["point"], [[-1, -1], [0, 1]])
    np.testing.assert_array_equal(result["end"], [[-1, -1], [1, 0]])
    np.testing.assert_array_equal(
        result["box"], [[-1, -1, -1, -1], [0, 0.25, 0.5, 0.75]]
    )
    for key in ("key", "amount", "direction"):
        np.testing.assert_array_equal(result[key], [-1, -1])
    for key, value in result.items():
        spatial = key in ("point", "end", "box")
        assert value.dtype == (np.float32 if spatial else np.int32)


def test_unlabeled_screenshot() -> None:
    """A standalone prompt keeps both text ends and the original orientation."""
    frame = Image.new("L", (7, 13), color=90)
    recipe = learn.Recipe(width=64, height=32, length=5)
    inputs = predict.observation(frame, "a b c d e f g", _tokenizer(), recipe)
    assert inputs.keys() == {"pixels", "ids", "lengths"}
    assert inputs["pixels"].shape == (1, 64, 32, 3)
    assert np.all(inputs["pixels"] == 90)
    np.testing.assert_array_equal(inputs["ids"], [[3, 4, 7, 8, 9]])
    np.testing.assert_array_equal(inputs["lengths"], [5])


def test_retained_copy_only() -> None:
    """Copy within either side, skipping hidden or interrupted occurrences."""
    rows = [
        _row("a b c d e f g", text)
        for text in ("a b", "f g", "b c d e", "b e", "c", None)
    ]
    rows.append(_row("a b e f e f g", "e f"))
    result = batch.pack(rows, _tokenizer(), 5)
    np.testing.assert_array_equal(result["ids"], [[3, 4, 7, 8, 9]] * 7)
    np.testing.assert_array_equal(result["lengths"], [5] * 7)
    expected = [[0, 1], [3, 4]] + [[-1, -1]] * 4 + [[2, 3]]
    np.testing.assert_array_equal(result["span"], expected)
    np.testing.assert_array_equal(result["handoff"], [0, 0, 1, 1, 1, 1, 0])


def test_open_app_requires_whole_tokens() -> None:
    """A substring inside a larger token can't represent the requested name."""
    app = dataclasses.replace(
        _row("abc a", "a"), action=records.ACTIONS.index("open_app")
    )
    rows = [app, dataclasses.replace(app, text="b")]
    result = batch.pack(rows, _tokenizer(), 2)
    np.testing.assert_array_equal(result["span"], [[1, 1], [-1, -1]])
    np.testing.assert_array_equal(result["handoff"], [0, 1])


def test_copy_ignores_metadata() -> None:
    """Copy from a task or plan even when the header says the same thing."""
    row = dataclasses.replace(_row("a b a", "a"), copy_ranges=((2, 5),))
    result = batch.pack([row], _tokenizer(), 4)
    np.testing.assert_array_equal(result["span"], [[2, 2]])


def test_repeated_byte_offsets() -> None:
    """Every UTF-8 token of a selected character must survive the cut."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {c: i for i, c in enumerate(alphabet)}
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    row = _row("a雪b", "雪")
    full = batch.pack([row], tokenizer, 5)
    np.testing.assert_array_equal(full["span"], [[1, 3]])
    cut = batch.pack([row], tokenizer, 4)
    np.testing.assert_array_equal(cut["span"], [[-1, -1]])
    np.testing.assert_array_equal(cut["handoff"], [1])
