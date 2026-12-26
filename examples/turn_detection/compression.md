# Turn weight archives

`compressed.load_winner(mode, run, model)` reads the winning training
run. For adapter runs it verifies the source revision and FP32 adapter
bundle. Upper runs also replace the last 2 speech layers and speech
output norm. Full runs load the [selected checkpoint](full.md). The
returned language stack uses the training library's grouped layout.

For each LoRA target, `merge` computes `W + (alpha / rank) * B @ A`
in FP32, then casts the result to BF16. Each of the 5 repeated groups
uses its own matrices. During INT4 training, `apply(..., skip_lora=True)`
prepares the fixed weights once. `merge(..., qat=True)` encodes and
decodes the freshly merged targets on every update and passes their
gradients through the quantization step.

Adapter recipes omit `settings.placement` for the original projection
set. `attention` selects 44 text projections and `conv` selects 26.
Both include 2 audio projector matrices. The loader checks each A/B
pair against that inventory. At rank 64 these runs train 9,814,016 and
10,665,984 parameters respectively. The rank 32 default trains 10,018,816.

When training sparse adapters with INT4, pass the same `placement` to
`apply` and `merge` so excluded text projections are quantized once.
The standard QAT run starts fresh adapters on every target after merging
the selected run. The BF16 rounding report covers only trained pairs.

## Coverage

Quantization covers the tied vocabulary, dense speech and language
projections, feed-forward matrices, attention gates, both projector
matrices and pointwise speech downsamplers. Norms, biases and spatial
or depthwise filters stay BF16. Computation uses decoded BF16 weights.
The reported bytes describe storage.

Each group of 128 input channels has an FP32 step size. The
[kernel guide](../../src/minifield_training/kernels/README.md#weight_codes)
defines the arithmetic. INT8 and INT4 use signed two's complement.
INT4 packs the earlier input into the low nibble. FP8 stores the E4M3FN
bits with finite saturation. BF16 is the uncompressed control.

## Files

`save(root, params, precision, metadata)` creates a new directory with
`manifest.json` and numbered safetensors shards. The manifest identifies
the precision, recipe metadata, group size, byte and parameter counts,
and SHA-256 of each shard. Quantized entries use `codes/` and `scales/`
prefixes. Remaining tensors use `bf16/`. The archive contains weights
only. Preserve the original run for resuming training.

`load(root, template, precision)` verifies the shard hashes, tensor
inventory, logical shapes and coverage against the supplied model
template. It returns the reconstructed BF16 mapping for evaluation.
