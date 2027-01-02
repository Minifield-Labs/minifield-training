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
and dataset as the trainer. The reference imports JAX for parity checks.
It runs without Optax.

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

For a comparison at multiple resolutions, [run the native box interface
on ScreenSpot-v2](screenspot.md#measure-the-released-d1-box-interface).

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

## Test retention with the original box head

Use the same offline CPU environment as the native reference. Start
a fresh process for each checkpoint. The loader measures the original
projection parity first. It then updates the reference model in memory
before the engine fuses its weights. The native box head stays fixed.
The SkyCUA decision heads never enter the native box engine.

```sh
export JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1
python -u -m examples.skycua.baseline --root "$HOME/sky" --no-header \
  --snapshot "$PARENT" --versus "$HOME/sky/plain.json" \
  --output "$HOME/sky/native-parent.json"
python -u -m examples.skycua.baseline --root "$HOME/sky" --no-header \
  --snapshot "$FULL" --versus "$HOME/sky/native-parent.json" \
  --output "$HOME/sky/native-full.json"
python -u -m examples.skycua.baseline --root "$HOME/sky" --no-header \
  --snapshot "$FULL" --detach-adapter --versus "$HOME/sky/plain.json" \
  --output "$HOME/sky/native-backbone.json"
```

Set `PARENT` to the final first-pass checkpoint. Set `FULL` to a full
checkpoint. Use the unmodified model's plain-instruction report as
`plain.json`. Each comparison checks the same queries and resamples
whole screenshots.

The adapter path adds `2 BA` to the 70 language projections in FP32.
Full checkpoints first install their image, merger and language weights
at the BF16 forward precision. `--detach-adapter` keeps only the changes
to those weights. This isolates how full training affected the original
box behavior after the adapter is removed.

The report counts changed FP32 parameters and those still changed after
BF16 rounding. It also gives the change in weights as a fraction of
their original L2 norm, before adding the adapter. Use `--parity-only`
with a snapshot to inspect the weights without running the queries.

### Check decisions on non-UI tasks

Use the 231 [public JevBench items](https://github.com/fstandhartinger/jevbench/tree/3cd93f656d066de417f3f3b3d4163fb7e53ece29/datasets/public) for evaluation only. The three files contain 139 choices,
74 yes or no questions and 18 ordinal scores. This measures changes in
native decisions on those public items. The official benchmark also uses
private data and a separate scoring procedure.

In the preparation environment, save the files under `$ROOT/decisions`.

```sh
mkdir -p "$ROOT/decisions"
revision=3cd93f656d066de417f3f3b3d4163fb7e53ece29
for tier in easy original hard; do
  curl -fsSL "https://raw.githubusercontent.com/fstandhartinger/jevbench/$revision/datasets/public/$tier.jsonl" \
    -o "$ROOT/decisions/$tier.jsonl" || break
done
```

Run each native evaluation in a fresh process with the CPU environment
above. The evaluator checks the SHA-256 of each file before use.

```sh
python -u -m examples.skycua.baseline --root "$ROOT" --decisions \
  --batch-size 2 --output "$ROOT/text-original.json"
python -u -m examples.skycua.baseline --root "$ROOT" --decisions \
  --batch-size 2 --snapshot "$PARENT" --versus "$ROOT/text-original.json" \
  --output "$ROOT/text-parent.json"
```

Only the state and question enter the native API. Score the highest
probability label. Use file label order to break ties. For ordinal scores,
match the level exactly. For binary questions, use the probability of
yes and its complement. Each tier reports gains, losses, prediction
changes and mean total variation from the reference distribution.
An output stores probability vectors and label indices. It omits prompts
and answers from the dataset.
