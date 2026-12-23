# Prepare teacher targets and frozen audio features

Run these commands from the training checkout in Colab. Start with the
[raw conversation cache](corpus.md). Set `RAW`, `TARGETS`, `FEATURES`,
`TEACHER` and `D1` to separate private directories. Set `PIN` to the
SHA-256 of the trusted teacher snapshot's `SHA256SUMS` before transfer.

## 1. Teacher on a CUDA runtime

Use the pinned local teacher environment, with Torch and torchaudio 2.9.1,
Transformers 5.19.0, safetensors 0.8.0 and the training library's numerical
and storage extras. Keep the checkpoint off the import path. The CLI verifies
the manifest and every root Python, JSON and safetensors asset before asking
Transformers to load the local engine. The verification covers runtime assets
only. Keep offline mode active for the whole subprocess.

```sh
HF_HUB_OFFLINE=1 JAX_PLATFORMS=cpu python -m examples.turn_detection.prepare teacher \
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
its Slaney filters. The CPU path uses `JAX_PLATFORMS=cpu`. On a configured
JAX GPU runtime, set `JAX_PLATFORMS=cuda` instead. Run the
[FP32 comparison](audio.md) before caching features at scale.

```sh
JAX_PLATFORMS=cpu python -m examples.turn_detection.prepare features \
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
publishes each complete session by renaming a staged file, then writes
`manifest.json` with a SHA-256 for each output. Interrupted sessions restart
at step 0. A completed manifest must match every file before reuse.

The session identity binds the raw bytes, split, perspective, teacher pin and
step count. Features also bind the teacher output bytes, encoder release and
mel bank. Bump the corresponding recipe version if any preprocessing,
teacher settings or encoder arithmetic change.
