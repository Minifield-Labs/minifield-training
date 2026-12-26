# Full turn-model training

Run `--mode full` with the [training CLI](training.md). Use one device,
one microbatch and a separate full mel cache. A real probe with
`--max-steps 2` follows the full learning-rate schedule. Omit that flag
to resume. The test split is opt-in with `--test` after selection.

The trainable tree includes every speech encoder layer, the projector,
all language layers and the entire tied embedding table. The selected
answer codes share those embeddings. Rows absent from both the prompt
and the selected output receive zero gradient.

Weights and gradients use BF16. The [Adafactor implementation](../../src/minifield_training/optimizers/README.md#bf16-adafactor)
keeps FP32 second moments. Its FP32 update uses stochastic rounding
when writing BF16 parameters, so a step smaller than a BF16 spacing
can still move a weight. Matrix updates use independent row and column
statistics for each leading layer. The peak learning rate defaults to
`1e-5` with 3% warmup and cosine decay. Each optimizer shape compiles
separately from backpropagation to keep temporary buffers small.

The gradient compiles in 3 parts to limit peak compiler memory. The
encoder produces 4 features per interval. The next stage differentiates
the normalized loss with respect to the projector, tied language model
and those features. The final stage recomputes the encoder and propagates
the feature gradient to every speech parameter. Each stage waits for the
preceding result on device. The optimizer still sees one complete gradient
per batch. Use `--trace-phases` to see where each compilation starts.

Each loss event in `events.jsonl` includes `updates_per_second` averaged
from the start of this epoch or its resume point. It includes compilation
and excludes batch loading, logging, validation and checkpoint writes.
`--trace-phases` synchronizes both phases and adds `gradient_seconds` and
`optimizer_seconds` per update. The optimizer timing includes scheduling
and finiteness checks. Use the second and later updates for warm timings.

## Checkpoints

Each epoch and each interrupted schedule capped by `--max-steps` writes
one checkpoint under `checkpoints/step-NNNNNNNN`. A positive
`--checkpoint-every N` also saves at global multiples of N without
restarting the epoch, data order, optimizer or learning-rate schedule.
The interval may change on resume. All snapshots are retained. Budget
the output volume for every save. A snapshot includes
roughly 4 GB of weights plus optimizer statistics. The writer groups
complete tensors into 512 MiB shards and publishes a directory only
after writing its SHA-256 manifest. Resume checks the data and model
identities, prompt, class weights, optimizer version, seed and schedule.
The full trainer and [adapter trainer](training.md) each hash their own
canonical `run.json` as UTF-8 without a trailing newline.
An interruption between saves replays the pending updates.

`selected.json` records the best validation step, its path relative to
the run and its run identity. Ties favor the earlier epoch. Training
stops after 2 epochs without improvement. `full_state.restore` accepts
the checkpoint root, a state template, step and identity. On resume,
`train_model.full_template` verifies the pinned source one tensor at a
time. JAX traces the release packing and Adafactor initialization to
derive shard membership, shapes and dtypes. Selection reuses that layout
after training and loads the original weights only for base scoring.
The trainer verifies the selected snapshot in full and releases its
optimizer statistics before scoring the selected weights.
The returned `params` mapping uses the same stacked language tensors as
`train_model.load(..., mode="full")`. Use `train_model.full_forward(..., scan=True)`
for native E validation and test replay. This matches the 5 groups of 3
speech layers scanned during training. BF16 rounding can differ between
scanned and unrolled computation. The CPU test compares all split gradients
to joint backpropagation with the same scan in BF16 and to the original
unrolled joint calculation in FP32. The shared precision replay keeps
the original unrolled path across candidates.

Preserve this checkpoint as the source for any later
quantization work. Compare lower-precision candidates with its BF16
predictions on the same validation examples.

## Large full-mel runs

Use the original `full/` format with a single complete `manifest.json`.
Keep the original validation and test recordings. Finish the training
inventory before enrolling the run. Use a separate output per configuration.

```sh
python -m examples.turn_detection.train --mode full --platform tpu \
  --model "$MODEL" --data "$FULL" --output "$RUN" --epochs 3 \
  --block-mib 1024 --rows 4 --checkpoint-every 1000 --max-steps 2 --trace-phases
```

Inspect the probe's device allocator peak and host memory separately.
An absent device counter appears as null. To continue, repeat the command
without `--max-steps 2 --trace-phases`. For a different row count, start a
new run. More rows change the number of updates and the gradients. The
full trainer uses one device and one optimizer step per batch.

The initial pass verifies holdouts and counts each fresh target once.
The [four-source cache](all_cache.md) can publish `full/streams.json`.
Its checksum covers the complete manifest digest, every training NPZ
digest, uncompressed byte and interval counts and teacher class totals.
The loader checks exact training membership and builds the index from
these counts, saving one cold pass through all training audio. New runs
bind the metadata to `stream-source.json` after all holdout checks pass.
Existing runs keep their original binding policy. Earlier caches without
a sidecar retain the initial full scan.

`blocks.json` stores the full manifest digest, per-session decoded byte
and window counts, global class counts and the ordering version. Its
digest enters `run.json`. Both paths produce identical block indexes for
the same data. A resume checks inventory and index identity, then skips
consumed blocks. Each training file is read once per visit. SHA-256,
uncompressed size and window count are verified against those same
bytes before use. For indexed streams the loader also checks all window
shapes, finite FP32 features and targets, interval counts and class totals.

Each epoch permutes the sorted training session keys using seed plus
epoch, groups whole sessions up to the uncompressed MiB limit and
shuffles windows separately within each block. Keep each individual
file below that limit. Partial rows carry across block boundaries.
Only the last update in an epoch can have unused rows. The epoch length
is the total number of windows divided by rows, rounded up. The block
limit applies to each training block. One CPU worker prepares the next
block while training consumes the current one. A probe reads only blocks
intersecting the requested updates. The trainer closes the block reader
before saving at the end of an epoch or a capped run. Periodic saves
within an epoch keep the reader open. Allow memory for 2 blocks, 1 NPZ,
the fixed holdouts, carry rows, metadata, JAX and checkpoint buffers.
FP32 mel data takes about 176 MiB per perspective-hour. The loader
reads the cache in place and requires no additional mel staging copy.

For a block run, `--test` writes `evaluations/native-test-receipt.json`
after scoring the selected weights with the scanned training forward.
The receipt binds both test outputs to the run, selection and checkpoint
manifest. Keep it for the [full-corpus comparison](all_eval.md).
