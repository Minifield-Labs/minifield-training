# Model families

Family configurations, checkpoint parameter mapping, block-stack assembly,
and cache adapters. Families compose `layers` and `kernels`; checkpoint
names and model configs never cross into them. A model module is mostly a
mapping from saved parameter names to shared weight packs plus the code that
decides which layer goes where.

`contracts.PretrainedModel[ConfigT]` defines config parsing, expected tensor
shapes, source dtype, and master validation. Each family implements that
interface beside its model code. `contracts.PretrainedSource` records immutable
file identities; the shared loader verifies them before admitting tensors.

`lfm2_5.pretrained` owns `Adapter` and the pinned `BASE` release:
`LiquidAI/LFM2.5-230M-Base` revision
`9d2be5519834990d30996f878b6771cccbd24f2c`. Obtain `config.json`,
`tokenizer.json`, and `model.safetensors` from that revision into one directory,
then explicitly compose the loader:

```python
from minifield_training.models.lfm2_5 import pretrained as lfm_source
from minifield_training.strategies import pretrained

cfg, parameters = pretrained.load_verified(
    directory, lfm_source.BASE, lfm_source.Adapter()
)
```

The pinned SHA-256 values verify each file
before the 132 BF16 backbone tensors become FP32 masters. The source is covered
by Liquid AI's LFM Open License v1.0. This repository doesn't redistribute its
weights or tokenizer. Forward numerical parity against the released weights is
still unverified here.

`lfm2_5.model.projection_names(cfg)` lists the exact attention, feed-forward,
and convolution projection matrices in this model's expected inventory.
Quantization strategies use it to select candidates before JIT; embeddings,
output heads, norms, and depthwise taps aren't candidates.

## MagicBox and bidirectional LFM

`lfm2_5.encoder` owns the pinned `LiquidAI/LFM2.5-Encoder-350M` release
`b886781f7c6f10ca9b7096e21b83e30a073c2f39`. Its adapter admits the 148 FP32
`lfm2.*` tensors, totaling 354,483,968 parameters. It composes centered
short convolutions, bidirectional pad-masked GQA, QK RMSNorm, RoPE, and the
family's SwiGLU blocks. A layer scan compiles one block per operator kind,
selecting each layer's original weights in order. Common tensors and each
operator's distinct tensors are stacked separately without dummy weights.
Every block rematerializes in reverse mode. Flat FP32 masters, checkpoint
names, and optimizer state retain their existing format. It doesn't
construct or load an unused vocabulary head. `encoder.MAX_SEQUENCE_LENGTH`
owns its admitted 8,192-token limit independently of the source RoPE metadata.
Passing `segment_ids` and per-segment `positions` together encodes packed rows;
each segment matches its separately padded encoding in FP32 and BF16 CPU tests.
`encode(..., attention_options=encoder.Attention(...))` selects the attention
kernel (`dense` or `splash`) and an optional ModernBERT-style layout: with
`local_window`, the first of every `global_every` attention layers stays
global and the others attend locally. Weights and checkpoints don't change.

`magicbox.model` accepts an injected shared encoder callable. Source tokens
are encoded once per request; independent schema rows read the resulting
source memory through 2 pre-norm fusion blocks. Defaults are width 256,
4 heads, FFN multiplier 2, dropout 0.1, and extraction match width 128.
One scalar candidate head serves both choice and score. Separate binary and
presence heads and token-membership logits complete the four output types.
Schema rows are encoded packed: `model.encode_schema` encodes every request's
packed sequences, `row_chunk` at a time, so `row_chunk` still bounds schema
encoder concurrency. Each fusion row gathers its tokens from the packed
projection inside the chunked row map, so the padded `[rows, schema_tokens]`
view never exists for all rows at once. The encoder callable takes
`(params, ids, mask, segment_ids, positions)`; source encoding passes `None`
for both. Fusion rows run in chunks without detaching either encoder path.

`magicbox.pointer` is the current MagicBox training model. One encoder pass
reads each request's questions, options, and source together. Every question
answers by pointing: start and end query/key projections score every token of
its request, and the objective masks them to the question's allowed tokens.
There are no per-type heads, fusion blocks, dropout, or per-row loops.
`pointer.forward` returns FP32 `[rows, questions, tokens]` start and end
logits. A CPU test compares them with an independent NumPy computation.
A row may pack several requests: the batch's `segment_ids` and `positions`
reach the encoder, and each question's allowed tokens stay inside its own
request. A CPU test checks that packed requests match separate rows in
losses, allowed logits, and gradients.

`magicbox.cache.SchemaCache` caches pre-projection schema token outputs for
inference. Call `get` before JIT tracing, supplying tokenizer, template, and
precision revisions in `context`. It binds packed schema inputs and immutable
encoder leaf identities, rejects replaced weights, and isn't serializable.
Pass the validated result as `schema_hidden` to the model. Training rejects
that argument. Fusion-only updates don't invalidate pre-projection caches.

CPU checks cover published tensor shapes, noncausal behavior, FP32/BF16
padding, shared gradients, permutation, 2/3/17/65 candidates, row chunking,
cache rejection, and packed versus one-row-per-sequence outputs and every
master gradient. Repeated and interleaved operator layouts also compare
outputs and every master gradient with the former unrolled schedule in FP32
and BF16. That comparison disables CPU excess precision to enforce the
declared BF16 rounding in both graphs. See
[the training guide](../../../docs/magicbox.md).

## Liquid d1-Omni

`d1_omni.pretrained.BASE` pins the config, tokenizer, and BF16 checkpoint
for `LiquidAI/d1-Omni-2B` at revision
`a0b7ef8eb06a45718a171cf08ac774a5d34432b8`. The model components retain
their original `model.*` names. Pass the release and required component
shapes to `strategies.pretrained.load_frozen` to skip unrelated towers.

`d1_omni.text.Config()` describes the 24-layer language model. Its 286
tensors contain 1,728,801,536 parameters. The default adapter updates the 13
convolution input/output pairs and 11 sets of Q/K/V/O projections,
adding 9,797,632 parameters at rank 32. The tied embedding and per-head
gates stay fixed. Use separate adapters per task.

`text.states(cfg, base, adapters, embeddings, slots=None)` returns the
normalized causal features for every position. Supply `[batch, count]`
indices to select states before the final normalization. `text.logits`
uses the selected form. The [SkyCUA policy](../../../examples/skycua/README.md)
reads image patches, prompt tokens and the final assistant slot together.
`tests/examples/test_skycua_policy.py` checks its gradients and padding.

`text.init_lora(cfg, key, rank, placement="all")` accepts `"attention"`
for Q/K/V/O across full and sliding attention or `"conv"` for convolution
input and output projections. Only selected projections allocate factors.
For a fixed seed and rank, each shared matrix starts with the same
factors across placements. Use
`text.lora_shapes(cfg, placement=...)` for the selected matrix shapes.
The turn trainer adapts both audio projector matrices for all 3 placements.

`text.logits(cfg, base, adapters, embeddings, slots, choices)` reads
preassembled sequences with one conversation per right-padded row. Each
slot sees only its own prefix. This is the causal language model path.
The default d1 set attention would expose later audio across slots.
The caller assembles embeddings and validates slot and token indices.
Only selected positions and vocabulary rows enter the tied projection.
An empty adapter mapping selects the base model.

The turn trainer calls `text.pack(cfg, base)` once after loading the
checkpoint. Layers 2 through 21 form 5 groups of full attention,
convolution, sliding attention and convolution. JAX scans those groups
with distinct weights and recomputes each group during backpropagation.
The other 4 layers run individually. Adapter tensors keep their original
names in optimizer state and exports. The scan stacks matching LoRA
targets across groups during the forward pass.

`tests/models/test_d1_text.py` checks a 3-layer, 8-channel FP32 CPU
decoder against NumPy FP64 at `rtol=3e-5, atol=4e-6`, FP32 and BF16
prefix isolation, and FP32 gradients through both adapter factors.
A small 24-layer fixture compares packed and flat logits with and without
adapters. It checks all 140 gradient tensors and reports relative L2
and maximum absolute error with full-strength residual branches.

### d1 image features

`vision.shapes(vision.Config())` selects the 138 image encoder and projector
tensors (189,380,352 parameters) at the same revision. Load them with
`strategies.pretrained.load_frozen` and `prefixes=vision.PREFIXES`. Call
`vision.pack(weights)` once to group the last 12 layers into 6 pairs.

`vision.encode(cfg, packed, pixels)` accepts a batch of RGB uint8 images
in NHWC order. Resize each screen with bicubic interpolation to a fixed
height and width divisible by 32. Apply that same geometry to labels.
The encoder normalizes pixels to [-1, 1], repeats the still image across
both temporal slices and processes 16-pixel patches in raster order.
The projector merges each 2-by-2 block into one token. A 384 by
640 image gives 240 tokens in 12 rows of 20, each 2,048 channels wide.
Insert those tokens between the vision markers. Dense attention is the
default. `vision.Config(backend="splash")` selects the TPU kernel.
The default encoder stops gradients at the output. Pass `trainable=True` for
full updates through both the image tower and projector. Backpropagation
recomputes each scanned pair to limit activation memory.

`tests/models/test_d1_vision.py` compares the full 14-layer schedule at
reduced widths with an independent block-ordered NumPy oracle. Its CPU
bounds are `rtol=3e-5, atol=4e-6` for FP32 and relative L2 below 3% for
BF16. The frozen output blocks gradients at the projector. To qualify
release weights, compare identical resized RGB inputs against the pinned
processor and `get_image_features` on both landscape and portrait grids
before evaluating the downstream policy.

### d1 audio features

See the [audio guide](../../../examples/turn_detection/audio.md) for the
speech tower, temporal alignment and projector.

`audio.log_mel` applies the same periodic Hann window and 400-point real
FFT on each backend. On CPU it dispatches one frame per FFT so changing
worker boundaries can't shift near-silent bins across the power floor.
Accelerators retain the batched transform. The CPU cache tests require
exact agreement for both extraction paths across a 128-step seam.

`d1_omni.pretrained.REFERENCE_METADATA_SHA256` binds all 37 top-level
Python, JSON and Jinja files used by the isolated CPU reference. The example
checks this digest before loading the released classes.

For turn adaptation, `audio.encode_stages` exposes the layer 15 input and
the normalized encoder output. `audio.audio_features` accepts per-row
signed start steps with 16 steps of history for the last 2 blocks or
60 steps for the full tower. Its output excludes that extra history.
The CPU tests compare padded and interior windows against uninterrupted
encoding, differentiate all selected FP32 tensors and exercise BF16 output.

Full training calls `audio.audio_features(..., full=True, scan=True)`.
A single scan body applies 2 convolutions and 1 attention block per
iteration, with separate weights for each of the 5 groups. The backward
pass recomputes each group. Layers 15 and 16 retain their existing path.
Stacking occurs inside the forward call so the optimizer and checkpoints
keep the original 170 flat keys. The feature cache and upper-only training
still use individually unrolled layers. The synthetic FP32 parity test
compares outputs, mel gradients and all 170 weight gradients.
