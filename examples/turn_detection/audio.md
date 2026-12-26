# d1-Omni audio features

`minifield_training.models.d1_omni.audio` maps the pinned d1 checkpoint's
170 encoder tensors (109,505,344 parameters) and 6 projector tensors
(5,772,800 parameters). The encoder combines a stride-8 spectrogram
downsampler with 10 causal convolutions and 7 local attention layers.
The projector uses affine LayerNorm, two biased projections and exact GELU.
Rank 32 updates on the two matrices add 221,184 trainable parameters.

## Cache boundary

Feed one 16 kHz mono stream at a time. For step count **T**, take exactly
`5120 * T + 240` samples. The 400-sample Hann window advances by 160, so
the last frame of each step uses 15 ms past the nominal 320 ms boundary.
Use the identical horizon for the target. Treat the final 240 samples as
overlap, never as a new interval. No clip-level normalization uses later audio.

`audio.log_mel` takes the released 201 by 128 Slaney filter bank and returns
128 by `32 * T` frames. `audio.encode` adds a batch dimension at input and
returns 4 vectors of width 768 per step. Pass the vectors to `audio.project`
inside the training loss so gradients reach both adapters. Rebuild cached
features if the recording, preprocessing, encoder weights or precision change.

`audio_cache.extract` bounds each call to 128 steps. The overlaps include
7 × 31 previous attention positions, 10 × 2 convolution taps and 1 position
for the downsampler, rounded up to 60 steps. Absolute rotary positions continue
across blocks. Right-padding occurs only after the last complete window.
Only real, new steps reach the result.

## CPU checks

Run `uv run --no-sync pytest tests/models/test_d1_audio.py` for synthetic
FP32 tests of the window boundary, projection, adapter gradients, causality
and overlapping versus uninterrupted encoding.

For the released checkpoint, use the verified local snapshot and the model's
matching Torch environment. The following calls assume the notebook loaded
`model` on CPU in FP32 eval mode and imported Torch. The reference reads the
actual audio tower and causal language model, bypassing set attention in the
higher-level question API. Release the reference model before loading JAX weights.

```python
import gc
import jax.numpy as jnp
from examples.turn_detection import audio_cache, parity, train_model
from minifield_training.models.d1_omni import audio, pretrained, text
from minifield_training.strategies import pretrained as loading

layout = train_model.template(directory)
oracle = parity.reference(
    torch, model, model.engine.media.processor.feature_extractor, layout
)
del model
gc.collect()
weights = loading.load_frozen(
    directory,
    pretrained.BASE,
    audio.encoder_shapes() | audio.projector_shapes() | text.shapes(text.Config()),
    prefixes=("model.audio_encoder.", "model.audio_projector.", "model.language_model."),
    dtype=jnp.float32,
)
print(parity.compare(oracle, weights, layout))
```

The 44-step fixture crosses both sliding windows. Maximum absolute FP32
errors must stay within 0.00002 for log-mel values, 0.002 for encoder and
projector outputs and 0.005 for each selected logit. The oracle and comparison
use identical waveform samples and filter coefficients. These bounds apply
to CPU FP32 and do not qualify BF16 accelerator arithmetic.

To cache one stream, load only the encoder with
`prefixes=("model.audio_encoder.",)` and call
`audio_cache.extract(encoder_weights, pcm, oracle["filters"])`.
Persist the returned FP32 array alongside its session identity.

## Reproducible reference command

Use a local snapshot at the pinned revision. Download its top-level
`*.py`, `*.json`, `*.jinja` and `model.safetensors` as regular files.
The example verifies the aggregate metadata digest and weights before
allowing the local Transformers loader to run snapshot code. Each reference
uses a fresh, isolated module cache.

```sh
python -m examples.turn_detection.verify --model /path/to/d1 --output /path/to/parity
```

The default runs separate CPU processes for the original Torch model
and JAX, in that order. For separate environments, pass `--stage reference`
with Torch and Transformers 5.19.0, then pass `--stage compare` with JAX.
Both stages use the training numerical and storage extras and tokenizers.
Keep `reference.npz` and `reference.json` together. The comparison checks
their digest, checkpoint revision and token layout. A successful comparison
writes maximum absolute errors to `parity.json`.

The CLI loads the feature extractor directly from the pinned processor
settings. This avoids allocating the fused language projections created by
the high-level decision API. Compare the reference digest in `parity.json`
against the current `reference.json` before using a prior result.

## Trainable speech layers

Run D starts each window at the input to layer 15, keeping layers 0 to 14
frozen. It updates the last 2 attention blocks and final RMS normalization
alongside the existing text and projector adapters. Each block can read
31 earlier tokens. The input therefore includes 16 extra steps (64 tokens)
on the left, enough to cover both blocks.

Run E starts at the 128-bin log mel and includes 60 extra steps to cover
the whole 238-token receptive field. Each biased downsampling stage clears
negative positions so its outputs at the start of a recording match the
unpadded encoder. Both modes pass absolute positions to RoPE and remove
the extra speech history before projection. The speech tower recomputes
block intermediates during backpropagation.

Use the same TPU environment and directories as the features stage. Choose
new directories for both derived caches.

```sh
python -m examples.turn_detection.upper_cache --raw "$RAW" --model "$D1" \
  --features "$FEATURES" --upper "$UPPER" --full "$FULL"
```

One pass checks recording hashes and playback order, reproduces the final
FP32 features for every interval and compares them with the original cache
using the encoder parity bound (absolute error at most 0.002, zero relative
tolerance). It prints the maximum absolute difference per recording.
New caches preserve the original labels and logits. Upper inputs have
shape [steps, 4, 768]. Full inputs have shape [steps, 32, 128]. A rerun
recomputes the comparison and checks existing sessions before reuse.
