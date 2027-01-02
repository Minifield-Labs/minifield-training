# Matched SkyCUA continuation

Start both arms from the same completed curriculum checkpoint. Use the
[checkpoint audit](metrics.md#compare-checkpoints) as the independent
reference. Keep the [original split and targets](records.md).

## Run

On the [training VM](README.md#train), set `PARENT` to the original
`step-XXXXXXXX` directory and `AUDIT` to its `checkpoints.json`.
Use a new output directory and private storage prefix for each arm.
Set `STOP_AT` to the Unix time for the last permitted update.

```sh
for mode in full lora; do
  python -u -m examples.skycua.continuation --mode "$mode" \
    --root "$HOME/sky" --parent "$PARENT" --audit "$AUDIT" \
    --output "$HOME/sky/$mode" --gcs "$DESTINATION/$mode" \
    --stop-at "$STOP_AT" || break
done
```

Use `--resume` with a complete snapshot from the same arm. The trainer
rebuilds its reference before restoring optimizer moments and the cursor.
Use `--evaluate-only` with `--resume` to check a restored snapshot.
Reuse the output directory to compare with the original scores.

Both arms shuffle all 238,394 first-pass observations with seed 402.
This includes replay and excludes padding. Batch size stays at 8. Both
runs reset the optimizer and train the same decision heads. The heads
use AdamW, gradient norm clipping at 1 and a peak rate of 0.00001.
Warm up for 300 updates and decay to one quarter with a cosine schedule.

- `lora` continues the rank 32 text factors with the same AdamW settings.
  The factors and heads have independent clipping groups.
- `full` keeps the original factors active and fixed. It trains all
  language weights, the image tower and merger. The unchanged low-rank
  residual preserves the initial function without a BF16 merge.
  Adafactor uses FP32 master weights and second moments. It warms up
  over 3% of the pass to 0.000001 and decays to one tenth.

The full pass uses BF16 forward weights. It differentiates the language
stack and heads first. The image backward pass recomputes the encoder
with the gradient of its projected tokens. This bounds activation memory.
The audio components stay outside both runs.

## Compare input sizes

Pass `--size 1152 768` to train at 864 patches per image. The default
keeps the parent's 768 by 512 canvas and 384 patches. Both sizes rotate
for portrait screens. Keep the same parent, mode, batch, learning rate,
prompt length, order, row count and update count.

The trainer checks the parent at its original size before the first
update. It then scores the same weights at the training size to measure
the effect of changing only the input. This second measurement becomes
the reference for drift. The checkpoint records its training dimensions.

Run each policy at both sizes. For the off-diagonal cases, keep the
original training arguments, add `--evaluate-only --resume "$CHECKPOINT"`
and supply `--score-size WIDTH HEIGHT` with a fresh output directory
and storage prefix. Only the evaluation report records this override.
The parent and the restored policy see the same canvas. The checkpoint
identity and the original reports stay unchanged.

Compare complete actions at fixed scoring size to test whether training
with more patches helps. Compare scoring sizes on one checkpoint to
test whether more pixels alone help. Use the same comparisons on
[ScreenSpot-v2](screenspot.md) with its own `--size` option.

For a matched comparison of 2 retention reports, use the command in
the next section with `--scale` in place of `--parent PATH`. It checks
the update, settings and screenshot groups, and records the training
and scoring sizes for both runs.

## Test patch-to-word attention

The screen comes before the instruction in the causal backbone. The last
slot sees both. The patch features can only see earlier tokens.
Use `--mode lora --match-prompt` in a fresh continuation to test whether
individual patches benefit from selecting words in the instruction.

The new branch uses 4 heads of width 64. Each normalized 256-dimensional
patch queries the final prompt states. The mask excludes the assistant
suffix and padding. Both the start and end queries see the refined patch
keys. The offset and box path keeps the original features. The action
slot, objective and order of observations stay the same.

The key and value projections use the continuation seed. A zero output
projection preserves the original pointer at step 0. The new 1,114,112
weights get their own optimizer group with norm clipping at 1 and a
learning rate 10 times the continued adapter rate. At the default
settings this peaks at 0.0001 after 300 updates. Gradients flow through
the shared adapters.

Keep `--match-prompt` on restore. Compare with the ordinary LoRA
continuation from the same parent, at the same size and step. Score
the trained checkpoint again with each of these flags in a fresh
evaluation directory. They also work in `examples.skycua.external`.

- `--ablate uniform` averages the visible prompt values for every patch.
- `--ablate off` removes the direct residual at the output projection.

Use `examples.skycua.retention --matcher` with the ordinary run or an
ablation as `--control` and the learned matcher as `--candidate`. Check
complete actions first, then inspect distant misses and ScreenSpot-v2.
Compare against the disabled branch to measure what remains after training
when the residual is removed. The uniform branch tests whether the model
needs patch-specific weights.

## Measure plan sensitivity

Compare the same 100 collaboration examples with their prior plan
attached and with the suffix removed. Repeat the comparison on examples
that admit a different plan of exactly the same token length. Pick the
first such plan from another image in cyclic validation order. Skip
truncated prompts and identical tokens for this second comparison.

```sh
python -m examples.skycua.plans --root "$HOME/sky" \
  --snapshot "$CHECKPOINT" --output "$HOME/sky/plan-effects.json"
```

For each policy and size, the two comparisons reuse the image features,
subgoal and preceding actions. The model sees only the input tokens and
image. Measure operation accuracy, location accuracy on labeled targets
regardless of operation, and the two together. Copy spans depend on
available wording, so these scores cover operation and geometry only.

Each difference is the score with the recorded plan minus the score
after removal or substitution. Intervals resample screenshots with the
substitutions held fixed. Report the denominator for each comparison.
Removing the suffix can change which earlier tokens fit. The same-length
substitutions control for this change. These exploratory results measure
sensitivity to the provided plan on a small subset.

## Separate explicit instructions from target selection

The desktop instruction probe reuses [ScreenSpot-v2](screenspot.md)
targets with the original question kept intact. It runs separately from
benchmark scoring. Use the same model directory and a fresh output file.

```sh
python -m examples.skycua.instructions --root "$HOME/sky" \
  --snapshot "$SNAPSHOT" --size 1152 768 --output "$OUTPUT"
```

Use only desktop frames in the distinct subset. The first comparison
changes just the `Find` prefix to `Act` and pairs target hits by screenshot.
The next 6 prompts request a click, right-click or double-click. Place the
verb before the question in one set and after it in the other.

Count operation matches, points inside the original box and successes on
both. For each alternative verb, `switch` requires the correct operation
on both its ordinary click version and the alternative. The `both` count
also requires both positions inside the original box. A tool's effect
on that control is outside this test. Keep the original labels, generated
requests and outputs out of the training stream.

## Retention

Both arms score the parent before training. Each group must reproduce the
original audit. The trainer saves weights and optimizer state at update
500 and every quarter pass. It scores all validation splits at these
milestones. An explicit stop saves a resumable checkpoint.

Use the final common update, or the same earlier checkpoint for both
arms. Set `STEP` to the 8-digit cursor.

```sh
python -m examples.skycua.retention \
  --parent "$HOME/sky/full/retention-00000000.json" \
  --control "$HOME/sky/lora/retention-$STEP.json" \
  --candidate "$HOME/sky/full/retention-$STEP.json" \
  --output "$HOME/sky/comparison-$STEP.json"
```

Score [complete decisions](metrics.md) separately on grounding and
each later stage's Act prompts. Report plan rows separately. The
validation splits overlap. Keep them separate.

Each report counts gains and losses against the parent on identical
rows. It records operation flips, the most frequent predicted operation's
share and the mean forward KL from the parent distribution in nats.
The mean change in the predicted start point uses normalized screen
coordinates on rows with labeled points. Per-operation groups reveal
rare regressions. The routing proxy has separate scores.

The paired comparison resamples whole screenshots 10,000 times. It
reports the difference in complete decisions and a 95% interval.
Compare full updates with the second LoRA pass to measure the gain
from the two training recipes at equal exposure. The optimizers differ.
These scores measure single decisions on the SkyCUA validation splits.

[Retest the native box interface](baseline.md#test-retention-with-the-original-box-head)
to check for changes with the SkyCUA heads removed.

## Isolate operation errors

Use `--evaluate-only --resume "$CHECKPOINT"` with the original output
directory. The evaluation checks the original scores before it writes
`choices-XXXXXXXX.json`. The head comparison covers only Act rows on the action
split. With `--gcs` it also verifies a private copy.

At each restore, capture the final features and operation logits inside
the prediction batch. Projecting the same features as a larger batch
can change a close decision. Report the number of changed operations
in `reprojection_flips` and the maximum absolute logit difference in
`reprojection_max_error`. For an exchange, compute both projections on
the same captured features. Add the difference between the swapped and
original projections to the observed logits. This isolates the change
in the operation matrix while retaining the original numerical baseline.
The original combinations must reproduce the operation and complete
decision for every row. Exchanging matrices leaves all point, key and
argument predictions with the model that produced the features.

The report shows per-operation counts, false positives and the full
distribution of selected operations. Top two counts use vocabulary order
to break ties. Average precision ranks all Act rows by the log probability
of each operation and treats tied scores as one threshold.
`raw_ap` uses the score before softmax. `equal_norm_ap` rescales the
logits to a common mean row norm before softmax. Both checks measure
ranking only. Neither changes the selected operation.

Supply the correct operation after prediction to test the other outputs
in isolation. `locations` counts rows that meet all required spatial tests.
Rows without location labels pass this test. `other_fields` also requires
all supplied arguments and a supported target. `complete` requires the
predicted operation too.

A successful exchange shows which combination recovers a skill on this
split. The weights and features can adapt together. A failed exchange
alone cannot establish that the model lost the skill. The report saves
aggregate counts and scores. Features and labels stay in memory only.

Supply `--operation-reference "$MIDPOINT"` during the first restored
evaluation to apply an additional operation matrix from a checkpoint
of the same run. The comparison checks the training identity and
parameter file digest. Only the matrix enters memory. The report
identifies the reference by its manifest digest.

The `click_probe` diagnostic multiplies the odds of a click by 0.8 on
Act tasks. It holds all other scores and arguments fixed. Count both
recovered decisions and correct decisions lost to this change. This
tests sensitivity to the click score at inference. Training with a
weighted loss can change the features too.

### Test when to use the keyboard

The `keyboard` report ranks all action tasks twice. One ranking uses the
sum of the predicted probabilities for keys and shortcuts. The other uses
the confidence of the most likely key combination. Both measure average
precision for identifying when the task requires a keyboard operation.

The offline comparison groups the two operations. It selects the keyboard
when either operation wins or their combined probability exceeds the
winning probability. The predicted key determines the operation subtype.
The key vocabulary distinguishes single keys from shortcuts.
`selected_complete` counts correct key predictions where the operation
already routed to the keyboard. Subtract `complete` to isolate subtype
fixes. Subtract `selected_complete` from `merged_complete` to isolate
additional recoveries from pooling the two probabilities. Count false
positives on other tasks and complete decisions on all rows (`merged_all`).
This comparison leaves the model and primary scores unchanged.

A restored evaluation writes `keyboard-XXXXXXXX.json` alongside the original
`choices` report. Rank tasks by the combined keyboard probability. Limit
false positives to 0.5%, 1% or 2% of the other tasks, rounding down.
Include 27 as a separate reference, the number of false positives from
the 384-patch full update in #32. The 1,915 negatives in this split give
limits of 9, 19, 27 and 38. Exclude an entire tie if it would cross a limit.
Report actual false positives. Count retrieved tasks and exact payload
matches separately for single keys and shortcuts. Use labeled validation rows
to inspect ranking. They supply no threshold to the policy.

### Rank proposed clicks

The restored evaluation writes `clicks-XXXXXXXX.json` for the parent
and restored policy. Use every predicted ordinary click on the 2,027
Act tasks, including calls where another action was required. Count
correct operations and complete decisions separately.

Rank the calls 3 ways. Use the probability of the chosen operation,
the probability of the most likely start patch and their product.
Keep up to 200, 500 or 1,000 calls per ranking. If a tie crosses the
limit, leave out that entire tie. Report the actual number selected.
Use complete divided by selected for precision and selected divided
by 2,027 for overall coverage.

These scores measure how well the existing outputs rank clicks. A
target can occupy several patches. Compare rankings within a resolution.
The product serves as a ranking score. The policy makes the same
predictions throughout.

### Check where the pointer misses

`targets` counts start locations on action tasks and grounding queries.
It scores locations independently of the selected operation. Separate
points without boxes from annotated boxes. A small box has at least one
side shorter than a grid cell. The right-click counts overlap these groups.

Each labeled start belongs to one group of outcomes.

- `hit` means the predicted point meets the original scoring rule.
- `offset` means the selected patch contains a possible hit.
- `adjacent` means only a neighboring patch could reach the target within
  one cell of the selection.
- `far` means neither the selection nor a neighbor could reach it.

Use the closed patch boundary for these upper bounds. For points,
measure the shortest normalized distance from the cell to the point.
For boxes, check whether the cell intersects the box. `far_top_five`
counts the far misses where one of the 5 highest-ranked patches could
reach the target. The model never receives the target during prediction.
