# Training d1 on turn states

## Session cache

Pass a local cache directory with `train/`, `validation/` and `test/`
subdirectories. Each `<session>.npz` contains aligned arrays. Use distinct
session IDs across splits. Group both perspectives from the same conversation
in one split before writing caches.

| Array | Shape | Storage |
| --- | --- | --- |
| audio | T × 4 × 768 | FP16 or FP32 pre-projector features |
| playing | T | Boolean playback flag |
| logits | T × 8 | FP32 raw teacher logits |
| labels | T | Optional signed human class IDs, -1 for missing |

Each step covers 320 ms. The dense batch strategy pads partial rows on
the right. Each window includes prior intervals as context. Only fresh
intervals count toward training and evaluation. `tests/examples/test_turn_data.py`
checks alignment, replay and split IDs.

`manifest.json` maps every relative split path (for example,
`train/a.npz`) to its SHA-256. The training reader verifies exact membership
and file contents before admitting any records.

## CPU and TPU smoke checks

From the repository root, choose a new persistent output directory.

```sh
python -m examples.turn_detection.train --platform cpu --smoke --output /path/to/smoke-cpu
python -m examples.turn_detection.train --platform tpu --smoke --output /path/to/smoke-tpu
```

The fixture uses a 16-channel model, rank 2 and synthetic streams. It trains
for 2 updates, verifies an immutable adapter export and writes replay traces.
Pass `--max-steps 1` on the first call to check resume on the second call.
`tests/examples/test_turn_training.py` covers this on CPU.

## Frozen-weight experiment

```sh
python -m examples.turn_detection.train --platform tpu \
  --model /path/to/pinned-d1 --data /path/to/features --output /path/to/run
```

Install the numerical and storage extras and the matching tokenizer package.
The frozen BF16 text tower and projector use the pinned release. The adapter
starts with a zero residual. The baseline uses those initial parameters and
the same answer slots as the trained model. See [evaluation](evaluation.md).

The readout promotes each selected slot to FP32 before projecting it
onto the 8 tied vocabulary rows. This keeps scores such as 1 and
1.0009765625 distinct when the underlying activations use BF16.
`tests/models/test_d1_text.py` checks that pair exactly.

Each row scores up to 32 intervals with up to 8 earlier intervals as history.
The default is 1 row per device, 1 microbatch and rank 32 with alpha 64.
Use `--rows`, `--microbatches`, `--epochs` and `--rank` to vary the recipe.
Alpha tracks twice the rank. The shared AdamW optimizer uses 1e-4 peak LR,
3% warmup rounded down and cosine decay over the planned 3 epochs.
Inverse square-root class weighting caps rare states at 3×. Each teacher
target contributes one KL term. An available human annotation adds one NLL.

`--max-steps` bounds an invocation without changing the learning-rate schedule.
Rerun against the same output directory to resume. Checkpoints contain FP32
adapter weights, both moments, step and data cursor. The reader verifies run,
optimizer, source and cache identity. Epoch validation selects the highest
teacher agreement macro F1. Choose `--select-human` at run creation to use
human validation macro F1. Check label coverage before opting in. The setting
is part of the run identity. A missing validation label set rejects that mode.
Two consecutive epochs without improvement stop training. The trainer
exports the selected epoch to `adapter/`. For new and existing exports,
it checks the run metadata and selected step before loading the weights,
then compares every tensor with the selected checkpoint.
After comparing candidates on validation, rerun the chosen command with
`--test` to score the held-out sessions. Synthetic smoke runs always exercise
the full evaluation path.

Short training probes that stop before the first epoch skip validation.
The untouched zero-residual adapters supply the baseline at that epoch.
Multi-device evaluation shards the same row axis as training. The CPU
fixture compares resumed weights and both moment trees with an uninterrupted
run, element for element.

`events.jsonl` records the visible device count and device kind on each
invocation alongside the cursor and number of trainable parameters.
The adapter, QAT and full trainers print each event and append the same
canonical JSON line to the log. Evaluation events include the evaluation
name, macro F1 and accuracy for each reference. Detailed metrics stay
in `evaluations/`.

The adapter belongs only to the turn task. Keep all ordinary d1 decisions
on the original base with an empty adapter mapping. The CPU fixture scores
a text-only decision before and after adapter updates and requires identical
base logits. Run metadata and evaluation metrics use staged JSON writes.
Synthetic smoke metrics use a separate `synthetic_` prefix.

The training loop compiles the adapter backward pass and AdamW update
separately to reduce host memory pressure during TPU compilation. The
optimizer schedule, checkpoint inventory and row sharding stay the same.
Use `--trace-phases` with a short probe to locate the active compilation or
execution stage. It waits for the device at each stage, so leave it off for
throughput measurements.

## Compare trainable components

Use the same session splits, teacher logits and playback timeline throughout.
Set a separate output directory for each run. The examples below use 3 epochs.
Pass `--max-steps 2` first to check compilation, then resume without the cap.

| Mode | Cached audio per interval | Trained parameters | Peak learning rate |
| --- | --- | --- | --- |
| `lora` | 4 × 768 final vectors | Text and projector LoRA | 1e-4 |
| `upper` | 4 × 768 inputs to audio layer 15 | LoRA plus layers 15 and 16 and final audio RMS norm | 3e-5 |
| `full` | 32 × 128 mel values | All speech, projector and text weights | 1e-5 |

The default mode is `lora`. Use `--learning-rate` to set a different peak.
The upper and full cache files must include a scalar `mode` field matching
the selected run. Original LoRA caches omit that field. Each window replays
16 extra audio intervals for upper training or 60 for full training. A
signed `audio_start` gives the absolute recording offset, including any
left padding. The audio encoder discards these extra intervals before the
text model sees the 8 history and 32 target slots.

```sh
python -m examples.turn_detection.train --platform tpu --model "$MODEL" \
  --data "$FEATURES" --output "$RUN/rank-64" --mode lora --rank 64
python -m examples.turn_detection.train --platform tpu --model "$MODEL" \
  --data "$UPPER_FEATURES" --output "$RUN/upper" --mode upper --rank 32
python -m examples.turn_detection.train --platform tpu --model "$MODEL" \
  --data "$FULL_FEATURES" --output "$RUN/full" --mode full
```

Upper training starts with the pretrained upper audio weights in FP32.
The `adapter/` bundle contains their complete updated tensors alongside
the low-rank matrices. Full training uses 1 microbatch and a factored
optimizer. Its `selected.json` identifies the winning full checkpoint.
See [full training](full.md) for optimizer and checkpoint details.
For each mode compare validation metrics before passing `--test` to
the selected run. Keep the original d1 weights for unrelated tasks.

See [precision comparison](precision.md) for validation selection, packed
exports and INT4 quantization-aware training.

## Controlled LoRA trials

Use a fresh output path per configuration. Placement and rare-window
sampling apply to LoRA only. [Full training](full.md) also accepts
`--checkpoint-every` and can stream a large mel cache with `--block-mib`.
To preserve existing run identities, the LoRA trainer omits 4 defaults
from `run.json` (`mode=lora`, `placement=all`, `checkpoint_every=250` and
`rare_extra=0`). Each override enters the checkpoint identity individually.

```sh
python -m examples.turn_detection.train --platform tpu --model "$MODEL" \
  --data "$FEATURES" --output "$TRIAL" --rank 128 --placement all \
  --checkpoint-every 1000 --rare-extra 0.1 --max-steps 2 --trace-phases
```

- `--placement all` updates attention Q/K/V/O and both convolution
  projections in the text model. Choose `attention` or `conv` to isolate
  those placements. All 3 options train both audio projector adapters.
  Alpha stays at twice the rank. Compare actual trainable counts because
  changing placement changes parameter count at fixed rank.
- `--checkpoint-every` sets a positive update interval (default 250).
  Epoch boundaries and capped probes still save their final step.
  With 40,075,264 trainable parameters at rank 128 and full placement,
  each FP32 adapter plus 2 optimizer moments takes about 459 MiB.
- `--rare-extra` defaults to 0. A positive fraction up to 1 requests that
  many additional windows relative to the original training count,
  rounded to the nearest integer with halves up. An empty request after
  rounding or no eligible windows raises an error.

The sampler uses raw teacher argmax on scored intervals only. It builds
seeded queues for third-party speech, interruptions, acknowledgements
and resumed speech. Each round draws one window per available queue,
starting with the least represented class by eligible window count.
A window can enter multiple queues and receive at most one extra pass.
The sampler stops when it reaches the quota or exhausts the queues.
Copies retain all context, playback and target masks. Only their batch
IDs change. The draws remain fixed across epochs and resume. The usual
epoch shuffle still applies.

`exposure.json` records the original window IDs in draw order, the class
behind each draw, actual and requested counts, and all 8 scored teacher
state counts before and after sampling. Its SHA-256 enters the run identity.
The event log contains the counts. The original training set determines
class weights. Validation and test windows stay unchanged. Extra training
windows increase the update count and stretch the learning-rate schedule.

For a fresh 2-update probe, inspect `events.jsonl` at `gradient.end`,
`normalization.end` and `optimizer.end`. Each synchronized event records
the 1-based update, device ID and kind, current allocator bytes, peak bytes
and device limit. Unsupported counters are null. The peak can include
earlier work in the process. Start a fresh process for each rank.
Resume with the same settings, omitting `--max-steps` and `--trace-phases`.
