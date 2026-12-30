# Prepare teacher targets and frozen audio features

Run these commands from the training checkout in Colab. Start with the
[raw conversation cache](corpus.md). Set `RAW`, `TARGETS`, `FEATURES`,
`TEACHER` and `D1` to separate private directories. Set `PIN` to the
SHA-256 of the trusted teacher snapshot's `SHA256SUMS` before transfer.

## 1. Teacher on TPU v6e-1 or v5e-1

The teacher stage uses a private JAX package on the same accelerator
as the student. Set `RUNTIME` to its local zip path and `DIGEST` to
the SHA-256 from the reviewed build. In the notebook, the archive lives
at `models/tpu_teacher-<prefix>.zip` with the first 12 hex digits of
that digest in place of `<prefix>`. A fresh process verifies and stages
the package, then calls `tpu_teacher.engine.create(model, pin)`. The factory
must check the checkpoint and supplied fixtures before it accepts data.
Each call to `infer_session(pcm, playing)` returns one ordered result per
interval. The CLI records the factory's report in `parity.json`.

```sh
HF_HUB_OFFLINE=1 JAX_PLATFORMS=tpu,cpu python -m examples.turn_detection.prepare teacher \
  --runtime "$RUNTIME" --runtime-sha256 "$DIGEST" \
  --raw "$RAW" --targets "$TARGETS" --model "$TEACHER" \
  --manifest-sha256 "$PIN" --limit 1 --steps 16
```

The first step receives 5,360 samples, each next step another 5,120.
Each perspective starts with a clean session and 4 silent preroll chunks.
The engine handles context resets. Each result retains the 8 raw FP32
logits in checkpoint order, aggregated and decoded class indices,
context position, reset reason and reset prefix index (-1 for none).
Keep these arrays private with the model and data.

## 2. Frozen features on a JAX runtime

Use the training library's numerical and storage extras plus Transformers for
its Slaney filters. Select TPU v6e-1 or fall back to v5e-1. Run the
[FP32 comparison](audio.md) before caching features at scale.

```sh
JAX_PLATFORMS=tpu,cpu python -m examples.turn_detection.prepare features \
  --runtime-sha256 "$DIGEST" \
  --raw "$RAW" --targets "$TARGETS" --model "$D1" --features "$FEATURES" \
  --manifest-sha256 "$PIN" --limit 1 --steps 16
```

Each session exposes `audio` of shape [steps, 4, 768], `playing` flags,
`logits` of shape [steps, 8] and signed `labels` for independent annotations.
Missing labels use -1. The trainer reads the result via `train_data.read`.

## Resume

The smoke settings select one session per split and up to 16 steps per
session. Remove both limits for the full corpus and choose fresh output
directories. Rerun the same command after an interruption. A single writer
publishes each complete session with `artifacts.files.staged_file`, then
writes `manifest.json` with a SHA-256 for each output. Interrupted sessions
restart at step 0. A completed manifest must match every file before reuse.
Evaluation uses the same helper for NPZ traces. It publishes the trace
first and the JSON metrics separately.

The session identity binds the raw bytes, split, perspective, teacher
identity and step count. Original, expansion, provisional and full-corpus
caches share the canonical JSON teacher identity
`[manifest_sha256, runtime_sha256, "tpu-v1"]`. Features also bind the
teacher output bytes, encoder release and mel bank. Bump the corresponding recipe version if any preprocessing,
teacher settings or encoder arithmetic change.

## Evaluation-only caches

For [external recordings](extra_corpora.md), use a separate root and pass
`--evaluation-only` to both `prepare` stages and `upper_cache`. The raw
manifest must declare `evaluation_only: true` and contain only test sessions.
Load these features with `train_data.read(..., evaluation_only=True)`.
Regular training still requires all 3 splits and rejects a test-only cache.

For the independent sample, run `data-realign` before extracting features.
The research stage passes `--use-onsets` with `--evaluation-only` to the
feature step. This verifies the raw recordings and the separate annotation
inventory. Each feature identity binds its labels to the same playback
timeline. The original recording cache and reference logits stay intact.
The training path rejects the onset option.

## Supplementary training caches

For fresh training recordings, choose a separate root. Pass `--train-only`
to `prepare teacher`, `prepare features` and `upper_cache`. The flag excludes
`--evaluation-only`. Onset overlays remain exclusive to external evaluation.

The raw manifest must declare `training_only: true`, with `evaluation_only`
absent or false. Each session belongs to `train` and lists its perspective
stems under `playing_steps`. The `raw_files` mapping must give the SHA-256
of every `train/<stem>.npz`. All 3 stages check those hashes and reject
extra recordings, missing perspectives and other splits. Use complete
feature inventories for upper-layer and mel conversion.

Verify a finished stage with
`train_data.verified_manifest(directory, train_only=True)`. Only the
training split is present. The ordinary trainer still requires all 3
splits. Combine the verified additional training records with the original
experiment in a new cache, preserving validation and test membership.
