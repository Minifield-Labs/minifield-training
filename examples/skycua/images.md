# SkyCUA image loading

Install the pinned Pillow release in the training environment. After
[staging](staging.md), pass the data directory and a fixed height and
width to the reader. Use one reader for both orientations.

```python
from pathlib import Path

from examples.skycua.images import Images

with Images(Path.home() / "sky/data", height=384, width=640) as reader:
    pixels = reader.load(record.image, portrait=record.height > record.width)
```

The [current frame reference](records.md) is the bare lowercase SHA-256.
Each miss reads one matching ZIP member and checks the encoded bytes
before decoding. The reader converts to RGB and uses bicubic interpolation
over the entire frame. Normalized coordinates stay unchanged. The array
is read-only uint8 in height, width, channel order. The
[image encoder](../../src/minifield_training/models/README.md#d1-image-features)
handles normalization.

`portrait=True` swaps the configured dimensions. Both orientations share
ZIP handles. The pixel cache keys include the orientation.
Batch threads can share a reader. It keeps at most `max_open` ZIP files
(default 128) and up to `cache_bytes` of resized pixels (default 128 MiB).
Set `cache_bytes=0` to disable the pixel cache. In-flight reads retain their
own member handles until they finish. Join the threads before leaving the
context. The reader releases both caches on exit.
