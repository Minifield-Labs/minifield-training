# Paired validation comparisons

Use one fixed reference and one or more saved validation traces during
tuning. Choose a new output path for each comparison.

```sh
python -m examples.turn_detection.validation \
  --reference "$REFERENCE/evaluations/validation-00005500.npz" \
  --candidate "$TRIAL/evaluations/validation-00005500.npz" \
  --candidate "$TRIAL/evaluations/validation-00011000.npz" \
  --output "$RUN/paired-validation.json"
```

Only regular `validation-NNNNNNNN.npz` or `base-validation.npz` files
are accepted. The reader shares the [external trace](independent.md)
shape and finiteness checks. Validation requires floating-point logits
and allows labels outside the external cue classes.
The reader checks session IDs and order, boundaries,
playback, labels and exact teacher logits across runs. It records a
timeline digest and each trace's SHA-256. It opens only the named traces.

`reference` and each entry in `candidates` use the same [evaluation and
action metrics](evaluation.md). The target is the raw teacher argmax.
`agreement.accuracy` pools all 320 ms steps. `agreement.macro_f1` averages
classes with teacher support. Read each class's support, precision,
recall and F1 alongside the average. `actions.early_responses` counts
simulated responses while the teacher still considers the turn open.

Each candidate's `delta` subtracts the fixed reference. Under
`conversations`, inspect each session's changes in accuracy and macro F1.
Each state lists teacher support, F1 change, recovered and lost correct
predictions, plus added and removed false positives. A session with zero
teacher interruptions can still gain false interruption predictions. The counts
show which conversations drove a gain on a rare state. Keep the test
split reserved until selection is frozen.
