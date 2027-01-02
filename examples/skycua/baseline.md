# Original D1 grounding comparison

Use the same 1,045 grounding validation records for both models.
The split has 918 controls with labeled boxes, 37 with only a labeled point,
and 90 absent targets. Repeated queries can share a screenshot.
Use the 263 distinct screenshots as clusters for uncertainty estimates.

## Setup

Use a separate CPU environment for the reference. Keep the training
environment and checkout unchanged. The comparison needs the numerical,
storage and image dependencies plus Transformers 5.19.0 with matching CPU
builds of Torch, torchvision and torchaudio. Use the same staged model
and dataset as the trainer.

```sh
export JAX_PLATFORMS=cpu
python -m examples.skycua.baseline --root "$HOME/sky" --prepare
HF_HUB_OFFLINE=1 python -u -m examples.skycua.baseline --root "$HOME/sky" \
  --output "$HOME/sky/original-d1.json"
```

Preparation downloads only public Python, JSON and Jinja metadata from
the pinned D1 revision. It links the existing weights on the same disk.
Both steps check the metadata and weight digests before any model code
runs. The offline step runs the [image parity probe](parity.md) before
loading the decision engine. Use `--parity-only` to stop after that check.

## Scoring

Each request sends the exact resized RGB image and one visible prompt
to D1's native `box` question. The engine processes each question
independently with `set_size=1`. The default batch size is 4 requests.

Run a second comparison with `--no-header` and a fresh output path.
This strips the Find prefix, platform and orientation from the prompt.
It keeps the instruction text and any following context. Both versions
use identical pixels and scoring. The output includes the prompt mode
and per-screen success counts in screenshot digest order. A single
fingerprint binds those counts to all parsed queries, independent of
the batch size.

The released engine returns no box when its calibrated presence falls
below 0.5. Map this result to `absent`. Otherwise, use the box center
for the click. Count missing predictions on visible controls as misses.
Compare `action_point_in_box`, `action_point_within_03`, absent precision
and absent recall using the [common score definitions](metrics.md).
This comparison measures grounding only. Score action selection on its
own validation split.
