# Build the full training cache on one TPU

Start with the completed [four-corpus training pool](all_corpora.md),
the original experiment's teacher labels, model and runtime archive, and
its `datasets/full` cache. Use the notebook's pinned TPU environment.
The first command processes one new recording, including both perspectives.
The second resumes from the committed streams.

```sh
export TURN_MAX_RSS_GIB=35
python -m examples.turn_detection.all_cache --root "$ROOT" \
  --runtime-sha256 "$RUNTIME_SHA256" --max-recordings 1
python -m examples.turn_detection.all_cache --root "$ROOT" \
  --runtime-sha256 "$RUNTIME_SHA256"
```

Add `--prelabels` to reuse [provisional labels](prelabel.md) produced
during data intake. Both paths recheck the completed raw pool and teacher
parity. The switch leaves final cache identity and admission rules intact.

The launcher monitors one child process. Run one writer per pool. It checks
the training plan and exclusions, matches the original teacher pins and
requires the private runtime to pass its parity fixtures before inference.
Use the same TPU type and runtime when resuming. The saved parity report
must match exactly.

Each perspective starts with a teacher reset. Its raw bytes are hashed
once at admission and decoded in memory. The teacher receives the same
playback flags used for training. Each 320 ms interval contributes 5,120
samples with 240 samples of shared lookahead. The mel extractor keeps the
original 128-step blocks and 60-step overlap, trims repeated context and
stores 32 by 128 FP32 values per interval. It skips the d1 speech tower.
Only teacher targets supervise these training intervals.

CPU checks use the shared frame-wise FFT to keep rounding stable across
worker counts. The TPU uses the original batched FFT. The tests compare
both extraction paths exactly on a ramp and a seeded broadband signal
with an impulse pair at the block boundary.

## Recovery and training

Under `datasets/all`, `cache.json` binds the source manifests, teacher pins
and filter recipe. Each `receipts/<stream>.json` binds both output hashes
to that plan. A restart completes a staged `pending` transaction before
reading the next stream. It verifies completed teacher bytes and mel file
sizes. The [full trainer](full.md) checks mel SHA-256 hashes at admission,
including same-size changes. Keep every receipt and both output trees.

The teacher manifest contains only training streams. The full manifest
adds byte-identical copies of the original 6 validation and 6 test streams.
Both manifests publish only after all pairs finish. Set the trainer's
`--data` to `"$ROOT/datasets/all/full"` or an exact local copy. A changed
input or output requires restoring the pinned bytes or using a fresh root.
