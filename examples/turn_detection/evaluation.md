# Turn-state comparisons

The base model and adapters use identical prompts, histories and playback
bits. Each step embeds the playback token, four audio vectors and a colon.
At that colon the tied language head scores A through H in order. No
teacher prediction or ground truth enters the sequence.

The ordered states are silence, user speech, third-party speech, turn
taken, acknowledgement, tentative end, resumed and confirmed end.
`evaluate.Evaluator` saves FP32 teacher and student logits, playback flags,
human labels and session offsets in each evaluation NPZ. Session i occupies
`offsets[i]:offsets[i+1]`. Predictions follow chronological order within
the session. Keep these traces for state-machine replay.

The JSON comparison distinguishes teacher agreement from each model's
accuracy on available human labels. Macro F1 averages classes with positive
reference support. Precision and recall use zero for a zero denominator.
Raw event starts must match the same 320 ms step. Turn-taking and
acknowledgement events count only during playback. An unlabelled previous
step masks that transition. A predicted end during speech, a turn takeover,
a tentative end or a resumption counts as a premature end step. Report these
as raw classifications, separate from decisions after temporal smoothing.

`tests/examples/test_turn_model.py` changes future inputs and checks earlier
logits. It also checks event starts across session boundaries.

## Replay and decision regression

`replay.trace` reports raw scores alongside simulated playback and turn
actions. A speaking, takeover or resumption prediction opens a turn.
A possible end prepares a draft once. Further speech cancels that draft.
A confirmed end can respond once per open turn. An interruption can stop
each uninterrupted playback segment once. An acknowledgement continues
active playback. Silence waits and third-party speech is ignored. The
recorded playback timeline remains fixed. Compare both streams at identical
320 ms offsets. This replay never speaks, starts work or writes to a device.

For both references, call `snapshot = replay.load(path)` once and pass
`snapshot` to each `replay.trace` call. Each trace needs unique Unicode
session names and at least 1 step per session. Standalone replay accepts
older traces without human labels. [Validation](validation.md),
[external scoring](independent.md) and the [comparison report](report.md)
require 1 signed integer label per step.

The default reference is the teacher's highest raw logit at each step.
Pass `decoded=root / "teacher-labels"` to `replay.trace` to measure the
same student against the teacher's final state after temporal decoding.
The reader checks the test session IDs and raw logits against the stored
teacher predictions. Both streams use the same action rules after state
selection. Agreement with either reference measures imitation.

Exact counts remain the primary timing measure. For stop, prepare,
discard and respond, the replay pairs remaining misses and extras one
320 ms step apart within each recording. It visits teacher actions in
order and takes the earlier student action first on a tie. Each action
can match only once. Subtract `one_step_early` and `one_step_late` from
each exact error count to find the remaining misses and extras.

`early_responses/<state>` counts simulated responses during speech,
takeover, tentative end or resumption. These counts can overlap the
timing pairs. A nearby prediction can still interrupt a speaker.

`decisions.measure` tests 48 fixed transcript requests with 8 in each of
6 routing categories. The native d1 single-question prompt includes any
prior dialogue, the transcript, and 6 choices. The last answer slot selects
the route by maximum logit. Run the same requests on the original model and
each reloaded checkpoint with the update active. Report correct answers,
lost correct answers and recovered errors. The task measures transcript
routing. The suite digest binds the prompt bytes, expected labels and
route order. The report checks this value for each checkpoint.
The independent speech comparison uses recorded audio.
