# SkyCUA for d1-Omni

The experiment starts from the original d1-Omni-2B vision and text
weights. An observation contains the current screenshot, a subgoal and prior
interaction history. The planner supplies the objective and any authored
content. The host retains control of execution and permissions.

[Stage the pinned inputs](staging.md) on the training machine. The first
pass uses the grounding, action, handoff and collaboration records, in that
order. Keep validation screenshots out of every training stage. Use the
published training split for optimization only. Skip the reasoning stage.

The [record contract](records.md) specifies the visible context, targets
and masks. The [image reader](images.md) verifies screenshot digests.

## Train

Use a Python 3.12 environment on one TPU with JAX 0.7.2 and libtpu 0.0.23.
Install the repository's numerical, storage and tokenizer dependencies,
plus Pillow. Run from the GitHub checkout with the package installed or
`src` on `PYTHONPATH`. The example expects the staged files in `$HOME/sky`.

```sh
python -u -m examples.skycua.train --root "$HOME/sky" \
  --output "$HOME/sky/run" --gcs "$PRIVATE_RUN_PREFIX" \
  --stop-at "$STOP_UNIX_SECONDS"
```

Set the private prefix to an empty Cloud Storage path. Allow time before
the instance deadline for the last [checkpoint](checkpoints.md). The
trainer saves on step 10, every 1,000 updates or 30 minutes, and at phase
boundaries. A save includes both AdamW moments. A `SAVED` record with
`mirrored=true` confirms the remote manifest and payload checks.

Use `--resume /path/to/step-XXXXXXXX` to restart from a saved update.
`--until-step N` pauses at update N. Use `--evaluate-only` with a
checkpoint to score all 4 validation files. Each stage has its own
[report](metrics.md). Different stages can reuse validation rows.

See [the second pass](continuation.md) for matched LoRA and full-weight
training, checkpoint selection and retention measurements.
[Compare input sizes](continuation.md#compare-input-sizes) to separate
the effect of more pixels at prediction time from training at that size.
[Measure plan sensitivity](continuation.md#measure-plan-sensitivity) by
removing a plan or replacing it with one of equal token length. The
[operation check](continuation.md#isolate-operation-errors) tests which
errors persist after exchanging the two operation heads.
[Rank proposed clicks](continuation.md#rank-proposed-clicks) by the existing
operation and patch scores at fixed call limits.

## Predict one decision

Use a checkout with the [training dependencies](#train) and a directory
named `step-XXXXXXXX` from a [checkpoint](checkpoints.md). Copy
`manifest.json` and `params.safetensors` into that directory. The base
weights are separate. Skip the first command if the base is already staged.

```sh
python -m examples.skycua.stage --root "$HOME/sky" --model-only
python -m examples.skycua.predict --model "$HOME/sky/model" \
  --snapshot "$CHECKPOINT" --image screen.png \
  --prompt "Act (desktop, landscape): Open the project named BaseJump."
```

For a grounding query, use a prompt like `Find (web, portrait): Search box`.
Use the [training format](records.md#what-d1-sees) for history and prior
plans. The command reads a local screenshot and prints one JSON object.
It loads the pinned base and the saved policy. For full-weight snapshots
it uses the learned image and text weights. It executes no UI actions.

The result contains every prediction head. Use the operation to select
applicable fields from the [record contract](records.md#targets). For
example, a click uses `point` and a drag uses both `point` and `end`.
The auxiliary box contains normalized left, top, right and bottom edges.
The `span` gives inclusive indices in the retained prompt tokens.
`action_probability` and `patch_probability` refer to their separate
heads. The host checks applicability, permission and screen freshness.

## Model

The [scheduler](schedule.md) adds 12% rehearsal from prior stages.
The [loader](loader.md) resizes screens to 768 by 512 or 512 by 768.
The frozen BF16 tower projects each frame onto 384 patches. The model
reads these patches and at most 224 [prompt tokens](batch.md) in a
single causal pass. It trains rank 32 LoRA on attention and convolution
projections. AdamW uses gradient clipping at 1, a warmup of up to 300
updates and cosine decay from 0.00008 to 0.00002.

The assistant slot predicts the native operation, keyboard or scroll
parameters, flags and a routing proxy. Two patch queries locate a start
and optional drag endpoint. The selected patch supplies fractional XY
offsets and box center and size estimates. The loss supervises local
geometry at the target patch. Inference selects the highest scoring
patch. Two text queries select the inclusive endpoints of a copy span.
The host validates span order and applicability before use.

The [optional prompt matcher](continuation.md#test-patch-to-word-attention)
lets each patch read individual prompt tokens in the same pass. The
prediction loader detects the extra weights from the checkpoint.

The loss adds operation and patch cross-entropy, twice the mean absolute
offset error, mean absolute box error and 0.25 times the sum of applicable
parameter and proxy losses. Each term uses only its labeled rows. The
fraction of real rows scales the loss on a partial final batch. Box center
offsets are capped at 5 box widths or heights.
Predicted softmax maxima are uncalibrated. They measure operation and
patch confidence separately.

The trainer checks a seeded 256-row grounding sample after 500 updates.
It also checks grounding and the current stage at transitions.
It evaluates the final model on all published validation rows.

Use the [native D1 comparison](baseline.md) to check projected features
and score the original box API on the same grounding queries.
[Check ScreenSpot-v2](screenspot.md) with the same evaluator for the native
box interface and trained pointer. The CPU reference runs independently
of the training optimizer.
[Compare each stage checkpoint](metrics.md#compare-checkpoints) on all
validation splits to measure how much earlier skills change.
[Verify the final checkpoint](metrics.md#verify-the-restore-and-compare-the-original-d1)
and compare grounding decisions by screenshot.

Sources: [SkyCUA-Data](https://huggingface.co/datasets/Accio-Lab/SkyCUA-Data)
by Guo et al., [SkyCUA paper](https://arxiv.org/abs/2612.48821) and
[LiquidAI d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B).
