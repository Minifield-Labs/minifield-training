# Paired external evaluation

`independent.load(path)` returns the validated arrays and per-recording
spans. Use `independent.require_same(left, right)` before comparing students
on [paired external traces](paired_external.md). To score both references
from one snapshot, pass the loaded trace to `independent.measure` twice,
once with `decoded=targets`. Both calls use the same student predictions.
The second still verifies the target files and every teacher logit.

Pass a completed external evaluation trace to
`examples.turn_detection.independent.measure(path)`. The function reads
only the saved NPZ and returns JSON-compatible metrics. Keep model choice
and thresholds fixed before reviewing these held-out results. Use
[the separate data pipeline](extra_corpora.md) to enforce the original
recording exclusions and test-only split. A trace alone cannot prove its
training provenance.

The reader requires 2 aligned microphone perspectives per conversation,
distinct external IDs, and one 8-class prediction per interval per model.
Each source is scored separately. For each corpus:

- `agreement` compares raw student argmax predictions with teacher argmax
  predictions on all 320 ms steps. Accuracy and macro F1 summarize imitation.
  Macro F1 includes classes with positive teacher support.
- `annotated` compares both models with the same independently annotated
  intervals from the [turn corpus](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-turn-104h).
  It is null when no annotations qualify. Its 2 confusion rows correspond
  to floor-taking interruptions and acknowledgement or continuer backchannels.
  Columns are take-turn (3), acknowledgement (4), and all other predictions.
  An off-class prediction counts as an error.
- `annotated.paired` reports pooled accuracy and how often both, only one,
  or neither model matched. A positive `student_minus_teacher` favors the
  student. The same statistics within each reference class give recall in
  `annotated.recall`. Counts include one selected step per supported cue.
  Unknown steps stay outside these comparisons. The labels cannot measure
  silence detection, independent endpoint quality, false stops across the
  full recording or response latency.

For each 95% interval, draw 2,000 bootstrap samples of whole conversations
with replacement, keeping both perspectives and model predictions together.
The fixed seed is 43. The [shared bootstrap sampler](../../src/minifield_training/evaluation/README.md)
starts a fresh stream per corpus here. Stratified comparisons use one
stream across the sorted strata. Recompute the pooled metric on every draw and report
its 2.5th and 97.5th percentiles. Longer recordings contribute more steps.
Annotation scores weight qualifying cues equally. Draws with no qualifying
cues are omitted for that metric, and `supported_draws` reports the count.
A missing denominator yields null. Fewer than 2 contributing conversations
give no interval. Estimates from small samples can be unstable, and shared
speakers across conversations may add dependence outside these clusters.

## Raw and decoded references

`independent.measure(path)` compares the student's top class with the
teacher's top class at each step. To compare the same student predictions
against the teacher's decoded sequence, pass
`decoded=extra / "teacher-labels"`. The annotated comparisons keep the
same human labels and paired conversation bootstrap. A decoded comparison
includes the teacher's stateful decision rules on its side only.

`teacher_trace.decoded(path, targets, evaluation_only=True)` checks the
test-only manifest and requires every perspective exactly once. It checks
each recording's raw logits against its span in the trace and returns
the signed int32 decoded vector in trace order. Use `evaluation_only=False`
for the original 3-split cache. Both modes require the full test inventory.

`independent.paired(counts, draws)` takes one row of cue count, teacher
hits, student hits and joint hits per conversation. Each draw is a row
of conversation multiplicities shared by both models and both speakers.
The [supplementary challenge](challenge.md) passes
`min_conversations=3` to this estimator. The default is 2.
