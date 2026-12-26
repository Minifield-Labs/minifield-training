# Paired external replay

Compare two students after freezing the primary results. From the checkout,
run the CPU diagnostic on the existing Drive traces.

```sh
JAX_PLATFORMS=cpu python -m examples.turn_detection.paired_external \
  --root "$ROOT" --pair B E --pair int4 qat-int4 --save
```

For a [frozen challenger](finalist.md), use `--pair E finalist-native`.
The native finalist's external trace uses merged BF16 weights for full
mel replay. Its original test trace used separate low-rank factors.
The other finalist names are `finalist-bf16`, `finalist-int4` and
`finalist-qat-int4`. QAT includes an extra training epoch.
For a [named full run](all_eval.md), use `--pair E "full-all-$ALL_RUN"`.

The command prints aggregate results. `--save` writes one aggregate JSON per
pair to `evaluations/paired-external/{before}-to-{after}.json`. It checks
saved trace hashes and requires identical sessions, offsets, playback flags,
teacher logits and labels. Both references use the same student predictions.
The decoded reference comes from checksummed per-session targets.
`verified_path(root, name)` checks each independent trace against its run.
For finalists, the scoring receipt must bind the selected adapter and the
manifests for both external cohorts.

Each row reports after minus before against teacher argmax or decoded states.
Use [human annotations](independent.md) separately for independent evidence.

- State F1 uses the full confusion matrix. Macro F1 averages states with
  positive reference support. Support counts steps for macro and rates,
  reference steps for each state and reference actions for event F1.
- Stop and response F1 use exact [replay](replay.py) matches, then allow
  unmatched actions to pair once within 1 step (320 ms) in either direction.
  Playback and state reset separately for each perspective.
- Rates count early responses, unmatched stops and stops on reference
  acknowledgements per hour of microphone input (11,250 steps). Unmatched
  stops remain after allowing the 1-step shift. A lower rate wins.

For each of 2,000 paired bootstrap draws (seed 43), sample 12 recordings with
replacement within each of the 3 corpora. The [shared sampler](independent.md)
visits processed, turn and v2 in that order using one seeded stream.
Keep both perspectives together.
Pool counts before recomputing each metric. The 95% interval uses the 2.5th
and 97.5th percentiles of supported differences, with at least 3 contributing
recordings. Wins, ties and losses count recordings equally. A recording or
draw without reference support drops out of that row. The JSON includes the
number of contributors, supported draws and absolute estimates. Intervals
describe individual comparisons without a multiple-comparison adjustment.
