# Compare selected checkpoints

Freeze the selection on validation before reviewing test scores. Run
one command per variant in the pinned single-device TPU environment
or use [the standalone GPU option](README.md#standalone-gpu-stages).

```sh
python -m examples.turn_detection.compare_runs --root "$ROOT" --variant C
python -m examples.turn_detection.compare_runs --root "$ROOT" --variant C --external
```

| Variant | Test predictions |
| --- | --- |
| A | Rank-32 run's original base-test trace |
| B | Rank-32 run's original adapted-test trace |
| C | Rank-64 adapter over cached encoder features |
| D | Upper encoder updates and adapter over the intermediate cache |
| E | Selected full-model checkpoint over mel windows |
| bf16, fp8, int8, int4, qat-int4 | Reloaded [precision](precision.md) traces from `--test` |

For C, D and E the command creates a missing `evaluations/adapted-test.npz`
under the selected run, using its own data digest, window settings, weights
and forward pass. It never trains or changes the selected epoch. A and B
depend on the original rank-32 test run. Precision variants depend on
their matching test runs under `checkpoints/precision/`.

Native replay verifies all 3 splits, including file hashes and unique
session IDs, against the original cache digest. It decodes only test
sessions, so mode and window checks apply to those sessions. Independent
replay requires a separate test-only cache.

Read `evaluations/comparison/<variant>/metrics.json` for each result.
The challenge uses the same checkpoint loader and source descriptor.
The report, finalist and paired replay check that descriptor against the
selected model before comparing traces.

- `replay` holds [agreement and simulated actions](evaluation.md).
- `decisions` contains expected and predicted routes in prompt order plus
  correct and total counts. Pair these with A by index to count lost and
  recovered answers. The routing probe uses merged, active model weights.
- `independent` starts as null. Pass `--external` to replay the merged model
  on `datasets/independent/full` and record [external metrics](independent.md).
  The new trace lives beside the report in `external.npz`.
- `source`, `paths` and `sha256` identify the descriptor and trace files
  relative to the experiment root. Repeating the command checks their
  digests and reuses completed measurements. Start a separate experiment
  root for a new dataset, model or protocol.

External scores use the same mel path for all models. The native test
replay for B, C and D retains separate adapters. Inspect the BF16
[merge control](precision.md#bf16-merge-control) to quantify differences
for the selected precision candidate.

With `--external`, `independent` uses raw teacher predictions and
`independent_decoded` uses the stateful teacher predictions from
`datasets/independent/teacher-labels/test`. The student predictions and
human labels stay fixed. Both reports use [the same schema](independent.md).
The decoded result records the teacher manifest and external trace digests
in `decoded_manifest_sha256` and `decoded_trace_sha256`. Repeating an older
raw-only comparison with `--external` adds those measurements from the
saved trace without running the student again. The command requests a
device only for new predictions or routing. It verifies cached inputs
and trace digests before reusing any result.

The [finalist stage](finalist.md) uses `compare_runs.native(..., cache=path)`
to score a separate adapter against its original or expanded feature
inventory. The supplied cache must match the training digest. Its test
trace goes to a separate finalist directory.
