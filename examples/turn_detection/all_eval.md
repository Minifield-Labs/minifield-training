# Evaluate a named full-corpus run

Choose a run before opening the held-out scores. Finish the
[full training](full.md) selection, then run its test stage once.
Keep the original B traces, teacher labels and both external cohorts in
place. Use the same checkout and the same named run on resume.

```sh
TURN_MAX_RSS_GIB=35 python -m examples.turn_detection.all_eval \
  --root "$ROOT" --run "$ALL_RUN" --revision "$REVISION"
```

The launcher bounds one TPU subprocess. It requires 32 scoring steps with
8 context steps. It verifies the source manifests, block index, selected
checkpoint and original 6 validation and 6 test file digests.
The block trainer's `evaluations/native-test-receipt.json` binds the
scanned test trace and its scores to the selected checkpoint manifest,
selection and run. The evaluator checks that receipt before loading any
weights. It copies the selected native test trace, checks the replay scores,
then reloads the full BF16 checkpoint for the original routing prompts,
36 external recordings and 24 challenge recordings. The external passes
use the same mel replay as E. Each trace must match B's sessions, offsets,
playback flags, human labels and teacher logits.

The complete directory appears at `evaluations/full-all/<ALL_RUN>` after
scoring succeeds. It holds `test`, `independent` and `challenge` NPZ and JSON
pairs, `metrics.json` and a receipt binding the revision, inputs and output
digests. It uses the [finalist](finalist.md) receipt format with an extra
revision field. Repeating the command verifies the receipt and reuses the
results.
Use a separate name for a new training run. The original 10-model report
and tuning results stay untouched.

`metrics.json` includes raw and decoded teacher replay, routing decisions,
independent scores by corpus, paired human challenge counts and differences
from B. Teacher agreement and accuracy on the human cues answer different
questions. The challenge intentionally samples frequent interruptions.

## Optional CPU comparisons

Use the same mounted root and a fresh process for these follow-ups.

```sh
JAX_PLATFORMS=cpu python -m examples.turn_detection.paired_external \
  --root "$ROOT" --pair E "full-all-$ALL_RUN" --save
JAX_PLATFORMS=cpu python -m examples.turn_detection.cue_timing \
  --root "$ROOT" --variant E --variant "full-all-$ALL_RUN"
```

[Paired replay](paired_external.md) keeps both perspectives of each
recording together. [Cue timing](cue_timing.md) scores each student and
the two teacher traces on the same human annotations.
