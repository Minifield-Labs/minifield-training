# Evaluating SkyCUA decisions

Create a `metrics.Report()` for each evaluation stage. Call
`report.update(pred, labels)` once per decoded batch. Pass the
[packed targets](batch.md) with a 1D `valid` mask for real rows.
Predictions use the same field shapes and units as the targets.
`report.result()` returns pooled scores and a `_support` denominator
for each. The accumulator retains only sums and counts.

All scores range from 0 to 1. Padding and masked targets contribute
nothing. A score with 0 support returns 0.

| Score | Denominator and success criterion |
| --- | --- |
| `action_accuracy` | Valid actions. The predicted operation matches. |
| `action_macro_recall` | Distinct target operations. Mean of their individual recalls. |
| `action_and_target` | All actions. Require the operation and all labeled locations. Use box inclusion for a boxed start, otherwise use the 0.03 tolerance. |
| `representable` | All actions. The key is supported and the full copy span is available when required. |
| `recorded_action` | All actions. Require `action_and_target`, representability, and exact matches for every supplied discrete argument and copy span. |
| `supported_accuracy` | The same decision test restricted to representable actions. |
| `predicted_absent` | All labeled operations. Fraction predicted `absent`. |
| `absent_precision`, `absent_recall` | Predicted and true `absent` rows respectively. Both operations are `absent`. |
| `point_in_box` | Labeled boxes. The predicted point lies inside or on the edges. |
| `box_iou` | Labeled boxes. Mean intersection area divided by union area per row. |
| `action_box_iou` | Same denominator, assigning zero overlap for the wrong operation. |
| `point_within_03` | Labeled points. Euclidean distance in normalized x and y is at most 0.03. |
| `unboxed_within_03` | Only points that lack a labeled box. Use the same 0.03 tolerance. |
| `drag_both_within_03` | Drags with both endpoints. Each endpoint meets the same tolerance. |
| `key_accuracy`, `amount_accuracy`, `direction_accuracy`, `handoff_accuracy` | Supplied labels for each field. Exact match. |
| `flags_accuracy` | Individual supplied flags. Exact match per bit. |
| `span_accuracy` | Complete copy targets. Both inclusive token indices match. |
| `handoff_precision`, `handoff_recall` | Predicted and labeled handoffs respectively. Both agree to hand off. |

The `action_` versions of the 4 spatial hit rates require the correct
operation as well. They keep every eligible target in the denominator,
including decisions with the wrong operation. The handoff scores measure
agreement with the [routing proxy](records.md#routing-supervision).
The recorded action score excludes this proxy. Correct `absent`, `done`
and `fail` predictions count as matches. The score measures one decision
against the annotation. Task completion requires an execution test.

## Compare checkpoints

Copy the 4 complete [stage checkpoints](checkpoints.md) into a single
directory. Keep the original directory names. Use the [training environment](README.md#train)
after the optimizer releases the TPU.

```sh
python -u -m examples.skycua.audit --root "$HOME/sky" \
  --snapshots "$HOME/sky/run" --output "$HOME/sky/assessment" \
  --gcs "$PRIVATE_ASSESSMENT_PREFIX"
```

The audit verifies each checkpoint against the original schedule. It
evaluates all 4 sets of weights on each validation split. The checkpoints
share image features for each batch. Compare the same split across
checkpoints to measure retention. Several splits reuse validation rows.

`checkpoints.json` contains the recipe, revisions, step numbers and
aggregate scores. Within each split, `all` covers every real row.
`task` covers the Act prompts. `lookup` covers Find prompts in later stages.
`plan` covers rows with an extracted prior plan. The plan group can overlap
other groups. The report also groups rows by orientation and reference
operation. Each `MATRIX` log entry pairs each score with its denominator.
The log omits scores with no observations.

Two controls repeat grounding with the final weights and original labels.
One permutes the images. The other permutes the tokenized prompts. Each
control sorts by screenshot digest within each orientation and rotates
the rows by half the group. Every donor comes from a different screenshot.
Both controls preserve the marginal distribution of the inputs.

## Verify the restore and compare the original D1

Use the complete final evaluation, the audit and the
[reference](baseline.md) run that recorded screen counts.

```sh
python -m examples.skycua.compare --audit "$HOME/sky/assessment/checkpoints.json" \
  --evaluation "$FULL_EVALUATION" --reference "$REFERENCE_JSON" \
  --output "$HOME/sky/assessment/comparison.json"
```

The comparison checks every score and denominator in the original final
evaluation against the restored policy. It verifies the model revision,
dataset revision, grounding query fingerprint and per-screen counts.
It then compares `action_and_target` for all 1,045 grounding queries.
The 95% percentile interval uses 10,000 paired bootstrap draws of 263
whole screenshots with replacement, seed 401. Each draw divides the
difference in correct decisions by its total number of queries.
This interval captures variation across screens in this validation set.
