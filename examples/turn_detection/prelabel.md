# Label completed batches during CPU intake

Use one idle TPU while the CPU data stage continues to write to the same
private Drive. Run this from the pinned TPU environment. Choose an absolute
batch number, starting at 1. For example, to process the first 22 batches:

```sh
python -m examples.turn_detection.prelabel --root "$ROOT" \
  --runtime-sha256 "$RUNTIME_SHA256" --through-batch 22
```

The launcher runs one guarded worker. It checks the frozen intake plan,
exclusion manifests, completed batch requests and the original teacher
pins. Each invocation reruns teacher parity. It skips known held-out IDs,
aliases and speaker pairs. Each stream uses a fresh teacher reset and
the final training key, checked PCM bytes and playback counts.

Only committed batches are eligible. The worker stops at the first missing
batch. A run started before `raw/train` exists reads from staging and stops
when intake starts moving files.

Relaunch the same command with `--through-batch 190` during raw verification
to label streams already in `raw/train`. The worker snapshots filenames
once, checks each new stream against its original batch receipt, and skips
files still in staging. It stops when `raw/manifest.json` appears. A stream
already in progress can finish. Final cache generation fills any gaps.

One writer
owns `datasets/all/prelabels`. Each entry commits the targets and receipt
together. No mels, raw files or training manifests are written there.

Wait for intake to finish and the TPU worker to exit. Then append
`--prelabels` to the [full cache command](all_cache.md). Final admission
still depends on the complete corpus scan, including cross-source audio
aliases. A provisional stream excluded by the final plan cannot enter the
training cache. Only final training keys are looked up. Each hit must match
the plan, batch, teacher and runtime pins, parity report, raw SHA-256 and
step count. The loader checks the target digest, schema and finite logits.
A missing entry uses ordinary inference. A changed entry stops the job.
Omit the flag to bypass provisional entries entirely.
