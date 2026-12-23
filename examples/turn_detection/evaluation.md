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
