# Projected image parity

Run this probe in the isolated CPU reference process with
`JAX_PLATFORMS=cpu` and `HF_HUB_OFFLINE=1`. The caller verifies the pinned
release with `strategies.pretrained.stage_reference` and loads
its local AutoModel in FP32 evaluation mode. Call the probe before accessing
`model.engine` or fusing projections.

```python
from examples.skycua import parity

scores = parity.compare(model, pinned_directory)
```

The fixture is a seeded 96 × 160 RGB uint8 array and its transpose.
The released `Lfm3VlImageProcessor` handles normalization, temporal
duplication and patch ordering with resizing disabled. The probe verifies
the 6 × 10 and 10 × 6 patch grids. Torch `get_image_features` projects
each to 15 vectors of width 2,048.

JAX loads the pinned BF16 image weights independently, expands them to
FP32, packs the tower and encodes the same pixels. Each output must have
shape `[1, 15, 2048]`. The probe compares all elements in token order with
the Torch output of shape `[15, 2048]`.

The probe logs a `VISION_PARITY` JSON line before enforcing both bounds
on each orientation. The maximum absolute error must be at most 0.002,
the existing d1 CPU projector tolerance. RMS error divided by reference
RMS must be at most 0.0001. This second check catches small errors spread
across many features. The report also includes absolute RMS and cosine
similarity over the flattened features. Shape, precision, nonfinite values
and zero norms fail before scoring.
