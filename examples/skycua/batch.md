# Packing SkyCUA decision batches

Load the base tokenizer once and pass [parsed records](records.md) in the
same order as the [screenshots](images.md).

```python
from tokenizers import Tokenizer

from examples.skycua import batch

tokenizer = Tokenizer.from_file(str(model_directory / "tokenizer.json"))
tokenizer.no_padding()
tokenizer.no_truncation()
packed = batch.pack(rows, tokenizer, length=192)
```

Only `Record.prompt` supplies text input. The tokenizer adds no special
tokens. A prompt over 192 tokens keeps its first 77 and last 115. Shorter
prompts get right padding with ID 0. Use `lengths` for the attention mask.

| Host array | Shape | Meaning |
| --- | --- | --- |
| `ids` | B × length | Visible token IDs |
| `lengths` | B | Number of retained tokens before padding |
| `action`, `key`, `direction`, `amount`, `handoff` | B | Decision labels |
| `flags` | B × 3 | Clear, select, enter |
| `point`, `end` | B × 2 | Normalized x and y |
| `box` | B × 4 | Normalized left, top, right, bottom |
| `span` | B × 2 | Inclusive first and last token of the copied text |

Coordinates use float32. All other arrays use int32. A value of -1 masks
that target.

For `type` and `open_app`, packing matches the exact payload against the
instruction and plan using character offsets. It trims whitespace at token
edges and keeps all byte tokens for each character. The first complete
match within either retained segment wins. A match crossing a cut, splitting
a token or missing from the prompt leaves the span masked and sets
`handoff` to 1 unless another complete occurrence survives.
