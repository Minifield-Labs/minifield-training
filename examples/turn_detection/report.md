# Publish the turn comparison

Run the [comparison](comparison.md) with external evaluation for A to E
and all 5 [precision exports](precision.md). Then use the same environment.

```sh
python -m examples.turn_detection.report --root "$ROOT"
```

The command reads existing local run artifacts. It runs no model and
requires no access token. Under `evaluations/comparison/`, it writes
`report.md` followed by `summary.json`, a list of display blocks of at
most 450 characters each. Each block repeats the header when a table spans
multiple displays. Both files are replaced only after validating the
complete comparison.

`held-out.json` preserves the full test replay for each of the 10 variants.
Under `runs.<variant>`, both `argmax` and `decoded` include an `agreement`
section with every state's support, precision, recall and F1, false and
premature ends, and event starts. Their `actions` sections retain the
complete matched, missed and extra counts, [one-step timing pairs](evaluation.md)
and premature replies by teacher state. The file includes the source
descriptor and trace digest per variant and the teacher manifest digest.

The reader verifies descriptor and trace hashes, compares the timelines
and external cache identity across all 10 runs, and recomputes replay and
paired external measurements from each trace. For each model it loads
1 test trace and 1 external trace. The timeline checks, onset check and both teacher comparisons use
the same arrays.
The reader checks all 48 transcript routes in prompt order, selected steps
against epoch logs and validation scores, and precision summaries against
model manifests and selection digests. It does not reload the model shards or
regenerate transcript responses.

The tables separate teacher agreement, simulated actions, transcript
routing and [sparse human labels](independent.md). Lost and recovered
count changes in correctness against the original model on identical
prompts. Delta columns are absolute differences in proportions. The
adapter and full-model training runs use different input caches. The
precision exports use a common replay from mel features.

The private speaker table compares opaque IDs from the 20h and independent
raw manifests. The report checks the exclusion manifest digest and rejects
a repeated unordered pair. It emits only counts. The count of people who
appear in multiple recordings may differ from the number of matching IDs
when releases use different identifier namespaces. Interpret intervals as
approximate recording-level estimates. They pool both channels per recording.

Every external trace must match the revised onset labels from
`datasets/independent/onsets` for each session, including unlabelled steps.
This catches stale traces even when all 10 runs used the same older labels.
The command checks the decoded manifest and trace digests and recomputes
both comparisons against the saved teacher outputs.

Teacher-argmax picks the highest logit on each step. Teacher-decoded uses
the stored streaming decision. Each comparison scores the same student
argmax on the same events. Tables show paired accuracy, interruption
recall and acknowledgement recall, including conversation-level bootstrap
intervals for rates and student minus teacher differences. Validation,
per-source agreement and action replay still use teacher argmax.

For the 20h test split the report also replays all models against
`teacher-labels` using the same recorded playback. The decoded table
includes action accuracy, early replies, stops during acknowledgements
and matched/missed/extra counts for stop and respond.
