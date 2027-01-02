# Numerical primitives

Reference and optimized numerical operations, numerical array aliases, backend selection, and the parity requirements that connect them. Kernels own normalization, attention, recurrence, and projections when their actual contracts justify sharing. Each optimized path needs independently established outputs, gradients, shapes, precision, and device evidence.

Status: normalization, attention, projection and selected-token scoring have
direct CPU tests. Layer tests cover FP32 rotation and convolution composition;
each contract below describes its evidence. Splash runs on CPU through Pallas
interpret mode and cuDNN wrappers through the `xla` implementation, so CUDA/TPU
qualification and performance evidence are still pending.

The executable dependency policy is [architecture.toml](../../../architecture.toml).
Document each added public contract, consumer, example, and test here.

`types.HostBatch` accepts int32 and float32 arrays, uint8 pixels and
boolean masks. The [SkyCUA loader](../../../examples/skycua/loader.md)
and `tests/examples/test_skycua_loader.py` cover the image and mask paths.

`quantization.codes` returns a matrix's U8 codebook indices and F16 group
scales, and `quantization.decode` turns them back into FP32; the fake
quantizer is exactly `decode(codes(w))`. Codes use the runtime's
`minifield.nf4.v1` and `minifield.ternary.v1` meanings.
Both codebooks stay on the host until decode. Importing the module leaves
the accelerator available for a child process.
`quantization.Group128Quantizer` implements ternary and NF4 fake quantization
for FP32 rank-2 matrices whose reduction width divides 128. Each group uses
its FP32 absmax converted to FP16 and back before decoding. Ternary uses
half-away threshold decisions; NF4 picks the nearest of 16 normal-float
levels, breaking ties toward the lower code. FP32 transition thresholds are
precomputed from exact codebook midpoints so rounding a midpoint doesn't
change nearest-level decisions. Zero and FP16-underflow groups
decode to zero. Forward values are decoded FP32; the master gradient uses
identity STE. CPU eager/JIT fixtures cover these semantics. TPU memory and
numerics remain unmeasured.

## Implemented contracts

### `normalization.rms_norm`

`rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array` applies
FP32-accumulated RMS normalization over the final axis. It casts `x` to FP32,
scales it by `jax.lax.rsqrt(mean(x * x, axis=-1) + eps)`, casts the normalized
values back to `x.dtype`, and multiplies by `weight` cast to `x.dtype` under
ordinary broadcasting. The result has the broadcast shape and `x.dtype`;
gradients keep the dtype of their respective argument. There is no shape,
epsilon, dtype or nonfinite validation: NaN inputs propagate and incompatible
broadcast shapes raise the usual JAX error.

```python
import jax.numpy as jnp

from minifield_training.kernels import normalization

x = jnp.array([3.0, 4.0], dtype=jnp.float32)
weight = jnp.array([2.0, -3.0], dtype=jnp.float32)
normalization.rms_norm(x, weight, eps=3.5).tolist()  # [1.5, -3.0]
```

Consumers: attention, convolution and feed-forward layers, plus final model
normalization. They all call this owner for the same RMS contract.

Evidence: `tests/kernels/test_normalization.py` covers eager and `jax.jit`
outputs, input/weight gradients, FP32/FP16/BF16 and mixed dtypes, ranks 1–3,
scalar/channel/broadcast weights, cast-order detectors, a zero row, FP16
overflow, broadcasting failure and NaN propagation.

### `attention`

Causal attention over `bthd` operands in four shapes, each with a `dense`
reference path (fully materialized score grid, FP32 softmax, GQA head
repetition) and optimized backends:

- `dense_causal_attention` / `cudnn_causal_attention` /
  `splash_causal_attention` for prefix-padded rows.
- `dense_prefix_causal_attention` / `cudnn_prefix_causal_attention` /
  `splash_prefix_causal_attention` for a shared prefix plus causal suffix.
- `dense_packed_causal_attention` / `cudnn_packed_causal_attention` /
  `splash_packed_causal_attention` for same-segment packed sequences.
- `dense_cached_attention` / `cudnn_cached_attention` for one query against a
  fixed-size KV cache prefix.

The `cudnn_*` functions take `implementation: Literal["cudnn", "xla"]`,
defaulting to `cudnn`; `xla` runs the same fused
`jax.nn.dot_product_attention` path without cuDNN. The `splash_*` functions
take `interpret: bool`, defaulting to `False`; `True` selects Pallas
interpret mode, the only supported path off TPU. `causal_attention`,
`prefix_causal_attention`, `packed_causal_attention` and `cached_attention`
dispatch on a `backend` name and raise `ValueError` for unknown ones.

```python
import jax.numpy as jnp

from minifield_training.kernels import attention

query = jnp.ones((1, 4, 2, 8))
key = jnp.ones((1, 4, 2, 8))
value = jnp.ones((1, 4, 2, 8))
mask = jnp.ones((1, 4), jnp.int32)
attention.causal_attention(query, key, value, mask, backend="dense")
```


### Projection and selected-token scoring

`linear.full_linear(x, weight)` projects `[..., in_channels]` activations
through `[out_channels, in_channels]` FP32 masters. It casts the master to
`x.dtype` before multiplication, requests `Precision.HIGHEST`, and returns
`[..., out_channels]` in the activation dtype. There is no bias.
All shared layer projections, model output heads and selected-token scoring
call this owner.

`selected_logits.selected_hidden_log_probs(selected, head, target_ids)`
projects `[selected_count, channels]`, casts logits to FP32, applies log-softmax
and gathers one target per row. `selected_token_log_probs` first gathers
`[batch_index, token_index]` positions from a hidden sequence. Both return
FP32 `[selected_count]`, materializing only the selected-row vocabulary grid.
Model scoring is their current consumer. Callers validate target and position
bounds.

`tests/kernels/test_linear.py` independently checks projection outputs and
input/master gradients, eager/JIT FP32, FP16/BF16 master-cast order and gradient
dtypes, FP32 scoring values/gradients, and selected-row gathering. Whole
mixed-precision scoring and accelerator projection paths remain unqualified.

### Rotation and convolution

`rotary.apply_rotary` accepts `[batch, tokens, heads, head_dim]`, rotates the
full even head dimension in split halves, and uses unscaled frequencies
`rope_theta ** (-2*i/head_dim)`. Positions may be scalar, `[tokens]` or
`[batch, tokens]`; omission uses token indices. Angles are FP32; sine and cosine
cast to activation dtype before multiplication. Attention layers consume it.

`convolution.gated_depthwise_convolution` returns
`c_gate * causal_depthwise(b_gate * values)` over `[batch, tokens, channels]`
with `[channels, kernel_size]` taps ordered oldest to newest. The segmented
variant excludes taps from different or zero segment IDs. The history variant
prepends `[batch, kernel_size - 1, channels]` gated inputs, allowing a one-row
history to broadcast across rows. `state_tail` extracts the last requested
number of valid columns, left-zero-filling short rows. Convolution layers own
the projection and residual around these kernels.

Direct layer tests cover their composition on small FP32 CPU inputs, including
independent outputs/input gradients, packed boundaries, prefix continuation
and token-cache state. See the [layer contracts](../layers/README.md) for the
exact evidence and remaining coverage.

`types.py` owns numerical array aliases and parameter-structure validation;
CPU metadata remains in `core`. Attention kernels are consumed by the shared
attention layer and keep their own independent backend tests in
`tests/kernels/test_attention.py`. CPU cuDNN-wrapper and Splash-interpret
checks don't establish CUDA or TPU qualification.

`bidirectional` adds XLA pad-masked GQA, centered grouped short convolution,
affine LayerNorm with FP32 moments, and inverted dropout. Empty attention
rows return zero. Optional packed `segment_ids` (0 for padding) confine
attention and convolution taps to one segment, and inactive queries return
zero. Analytical tests cover segment-local averages, boundary taps, and their
gradients. Analytical CPU tests cover integer/boolean masks, exact
convolution boundaries, and input gradients. TPU qualification runs in the
MagicBox notebook's full-model startup cell.

`bidirectional.attention(..., window=W)` limits each query to keys at most
`W // 2` positions away; segments still bound it. `backend="splash"` runs
`attention.splash_bidirectional_attention`, a noncausal Splash kernel with
segment IDs and a static full or local mask, so the score matrix is never
materialized and distant blocks are skipped. Unpacked dense rows leave padded
query outputs unspecified, since nothing reads them; Splash zeroes them. CPU
tests compare Splash in interpret mode with the dense path on active tokens,
packed and padded, global and local, with grouped KV heads. TPU speed and
memory are unmeasured.

### Causal windows and partial rotation

`dense_causal_attention(..., window=32)` and
`causal_attention(..., backend="dense", window=32)` admit the current
token and up to 31 preceding positions. Masked keys stay excluded.
A window with no active key returns zero and contributes zero gradients.
`window=None` keeps the original full history. Other backends reject a
specified window. The d1-Omni text and audio stacks use dense windows.

`rotary.apply_rotary(..., head_dim=128, rope_theta=1e6, pairs=32,
accumulate_fp32=True)` rotates only the first 32 pairs using frequencies
for the full 128 channels and leaves the remaining pairs unchanged.
The d1-Omni text stack uses the FP32 option to round cosine and sine to
activation precision, then multiply and add in FP32 before casting back.
`tests/kernels/test_causal_window.py` covers CPU mask boundaries, gradients,
frequency progressions and partial rotation.

### `weight_codes`

`encode(weight, precision)` returns unsigned bytes plus one FP32 step
size for each group of 128 input channels. The last axis is the input
width. The group size for smaller fixtures is `gcd(width, 128)`.
Each group uses its own absolute maximum divided by 448 for E4M3FN,
127 for signed INT8 or 7 for signed INT4. Zero groups store a zero
scale. Rounding uses nearest-even ties.

```python
codes, scales = weight_codes.encode(matrix, "int4")
weights = weight_codes.decode(codes, scales, "int4")
```

`decode` returns BF16 weights. `effective(..., ste=True)` uses the
same decoded values with an identity gradient. The turn experiment
calls it after merging each trainable low-rank correction.
`tests/kernels/test_weight_codes.py` checks FP8 bytes against native
E4M3FN, both signed layouts, group isolation, zero groups and the
gradient through stacked matrices.
