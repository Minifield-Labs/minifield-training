# Compare packed turn models

Run after all [training variants](training.md) have written validation traces
and selected their checkpoints. Point `--data` at the full mel cache. Use a
fresh output directory for a different group of candidates.

```sh
python -m examples.turn_detection.precision --platform tpu \
  --model "$MODEL" --data "$ROOT/datasets/full" \
  --output "$ROOT/checkpoints/precision" \
  --candidate lora "$ROOT/checkpoints/lora/rank-32" \
  --candidate lora "$ROOT/checkpoints/lora/rank-64" \
  --candidate upper "$ROOT/checkpoints/upper/rank-32" \
  --candidate full "$ROOT/checkpoints/full-sft"
```

## Selection and replay

Every variant checks the full cache inventory, all session hashes and
session ID uniqueness across splits. The selection digest still covers
the whole manifest. The driver decodes validation sessions for every
variant, test sessions with `--test` and training sessions only when
building a QAT model. Mode and window checks apply to decoded sessions.
After publishing the QAT model, the driver releases the training windows
before reloading the export for scoring.

The driver compares each selected checkpoint's validation trace with the
mel cache. Session order, offsets, playback, labels and raw teacher logits
must match. It recomputes macro F1 against the teacher on these intervals.
The first candidate wins a tie. `selection.json` binds the result, checkpoint
descriptors and cache digest to all subsequent runs.

By default each variant runs in a separate process. To run just one, add
`--variant bf16`, `fp8`, `int8`, `int4` or `qat-int4`. A completed model
directory is immutable. The driver reloads its packed weights and replays
the full speech, projector and language stack on the original mel windows.
The BF16 baseline also uses that path, including the merged LoRA matrices.
Small differences from earlier cached-feature evaluations can occur when
the merge or the speech tower rounds values to BF16.

When restoring a full winner or a precision export, the driver checks
the live source hashes and verifies each requested BF16 tensor. It traces
the packed layout with `jax.eval_shape` so only the restored model stays
in memory. Adapter merges still load the base weights.

Each variant has a `model/` directory with a manifest and packed weights.
See the [storage format](compression.md) for coverage and encoding details.
The variant's `summary.json` records the complete model directory size,
reconstructed BF16 weight bytes, validation accuracy and macro F1.
Its `evaluations/validation.json` contains detailed metrics. The matching NPZ holds
chronological teacher and student logits for [review](adjudication.md).
Run with `--test` only after selecting the variant for held-out scoring.
Held-out metrics stay separate under `summary.json` keys `test` and `extra`.
The research and finalist launchers skip a held-out replay once the model
manifest, test metrics in the summary and `evaluations/test.npz` exist.
BF16 also requires `evaluations/merge.json`. A validation-only summary
leaves held-out replay pending.
For an independent test-only cache, pass `--extra /path/to/extra/full`.
Use `precision.load_export(root, model, variant)` to obtain the text config,
prompt layout and reconstructed model for other tasks.

## Quantization-aware training

Post-training variants encode the selected weights once. The QAT run adds
fresh rank-32 LoRA factors to the merged text and projector matrices. Before
training it applies INT4 to eligible fixed weights. Each forward pass merges
the current residual with alpha 64, then simulates INT4 rounding on those
updated matrices. A straight-through estimator sends the gradient to the
residual. The base weights stay frozen.

Training uses the same masked distillation objective, 1 epoch, 1 row per
update, a peak learning rate of 3e-5, and AdamW with warmup and cosine
decay. Checkpoints under `qat-int4/training/` hold the residual, optimizer
and data cursor. Pass `--variant qat-int4 --max-steps 2 --trace-phases`
to probe, then rerun without the cap. The trace prints device byte counts
when the accelerator exposes those counters. Export merges the selected residual
into the original winner, packs it once and evaluates the reloaded artifact.

QAT gets an extra epoch of training. Its difference from INT4 PTQ includes
both the extra updates and exposure to simulated rounding.

The comparison measures the effect of storing the weights at reduced
precision. The replay kernels consume reconstructed BF16 weights.

## BF16 merge control

`bf16/evaluations/merge.json` compares the native selected validation
trace with the reloaded BF16 model. For an adapter winner it also runs
a separate replay with the same mel inputs and BF16 speech weights,
keeping the low-rank factors separate. Compare `native_to_replay` and
`merge_only` to distinguish the speech path from merging the projections.

Each comparison reports class changes, mean KL in nats, maximum absolute
logit error and per-class F1 changes. The rounding check counts nonzero
dense corrections that disappear when added to BF16 weights and stored
back in BF16. The repeated middle layers are counted in stacked groups.
