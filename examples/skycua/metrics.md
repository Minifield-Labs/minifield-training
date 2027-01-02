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
| `absent_precision`, `absent_recall` | Predicted and true `absent` rows respectively. Both operations are `absent`. |
| `point_in_box` | Labeled boxes. The predicted point lies inside or on the edges. |
| `box_iou` | Labeled boxes. Mean intersection area divided by union area per row. |
| `action_box_iou` | Same denominator, assigning zero overlap for the wrong operation. |
| `point_within_03` | Labeled points. Euclidean distance in normalized x and y is at most 0.03. |
| `drag_both_within_03` | Drags with both endpoints. Each endpoint meets the same tolerance. |
| `key_accuracy`, `amount_accuracy`, `direction_accuracy`, `handoff_accuracy` | Supplied labels for each field. Exact match. |
| `flags_accuracy` | Individual supplied flags. Exact match per bit. |
| `span_accuracy` | Complete copy targets. Both inclusive token indices match. |
| `handoff_precision`, `handoff_recall` | Predicted and labeled handoffs respectively. Both agree to hand off. |

The `action_` versions of the 3 spatial hit rates require the correct
operation as well. They keep every eligible target in the denominator,
including decisions with the wrong operation. The handoff scores measure
agreement with the [routing proxy](records.md#routing-supervision).
