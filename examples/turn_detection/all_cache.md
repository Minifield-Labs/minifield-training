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

The worker schedules only missing streams from the requested number of
recordings. Resuming a half-finished pair counts as 1 new recording. One
CPU thread reads, hashes and decodes at most 1 perspective ahead.
Cache extraction and block training use the same `stream.read_ahead`
iterator. Both release the current buffer before advancing. Inference,
teacher resets, mel extraction and writes stay on the main thread in
recording order. A failed read surfaces when its turn arrives, preserving
the previous receipt.

The teacher receives the same
playback flags used for training. Each 320 ms interval contributes 5,120
samples with 240 samples of shared lookahead. The mel extractor keeps the
original 128-step blocks and 60-step overlap, trims repeated context and
stores 32 by 128 FP32 values per interval. It skips the d1 speech tower.
The writer requires FP32 mels and a label of `-1` at every interval.
Only teacher targets supervise these training intervals.

CPU checks use the shared frame-wise FFT to keep rounding stable across
worker counts. The TPU uses the original batched FFT. The tests compare
both extraction paths exactly on a ramp and a seeded broadband signal
with an impulse pair at the block boundary.

## Recovery and training

Under `datasets/all`, `cache.json` binds the source manifests, teacher pins
and filter recipe. Each `receipts/<stream>.json` binds both output hashes
to that plan. Keep every receipt and both output trees.

For each perspective, the worker builds both NPZ files in local temporary
storage and hashes them there. It reads the saved teacher logits, counts
each interval once and sums uncompressed ZIP member sizes. Each output
and the receipt gets its own sibling `.part` file on the mounted volume.
After flushing each file the worker requests `fsync`, closes it and checks
its length. It tolerates unsupported sync calls (`ENOSYS`, `ENOTSUP` or
`EINVAL`). Other sync failures stop the run.

The worker renames the staged receipt to `receipts/<stream>.intent`,
publishes the 2 NPZ files within their own directories, checks the teacher
hash and mel size, then renames the intent to the final receipt. Restart
with the same command. It finishes existing intents and legacy `pending`
transactions before new work. Unfinished copies before an intent are
replaced when that stream runs again. Existing final files stay intact.

Before pausing or publishing after extraction, the worker reads every
receipt again, verifies teacher hashes and checks training and held-out
mel sizes. A mount may still serve cached data before remote writes settle.
The [full trainer](full.md) checks each mel SHA-256 on read, including
after a restart.

Once all new-format receipts are present, `full/streams.json` binds training
stream hashes, sizes, interval counts and class counts to the completed
manifest. The block trainer uses this index to set up training without a
separate pass over the training audio. For older caches, the worker prints the
number of receipts missing stream metadata and the trainer builds its
index using the original verified scan. Validation and test files stay outside the index.

The teacher manifest contains only training streams. The full manifest
adds byte-identical copies of the original 6 validation and 6 test streams.
Both manifests publish only after all pairs finish. Set the trainer's
`--data` to `"$ROOT/datasets/all/full"` or an exact local copy. A changed
input or output requires restoring the pinned bytes or using a fresh root.
