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
one checkpoint under `checkpoints/step-NNNNNNNN`. A snapshot includes
roughly 4 GB of weights plus optimizer statistics. The writer groups
complete tensors into 512 MiB shards and publishes a directory only
after writing its SHA-256 manifest. Resume checks the data and model
identities, prompt, class weights, optimizer version, seed and schedule.
An interruption between saves replays the pending updates.

`selected.json` records the best validation step, its path relative to
the run and its run identity. Ties favor the earlier epoch. Training
stops after 2 epochs without improvement. `full_state.restore` accepts
the checkpoint root, an initialized state template, step and identity.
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
