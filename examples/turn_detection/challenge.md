# Supplementary interruption challenge

Run after the [primary comparison](report.md). The sample contains
24 conversations from the otoearth turn corpus with 2 perspectives each.
12 were selected from the competitive stratum and 12 from the cooperative
stratum using annotation counts. A conversation can contain both event
types. The results describe this enriched sample separately from the
original holdout. Keep the derived traces private under the
[dataset terms](extra_corpora.md#sources).

Use a separate single-device TPU process for each frozen variant
or use [the standalone GPU option](README.md#standalone-gpu-stages).

```sh
python -m examples.turn_detection.challenge --root "$ROOT" --variant A
```

Variants are A, B, C, D, E, bf16, fp8, int8, int4 and qat-int4. Each
loads the selected model from the primary comparison. B, C and D merge
their adapters before scoring. The shared [mel replay](precision.md)
reads `datasets/challenge/full` in chronological order. Each recorded
label vector must match the [onset sidecar](extra_corpora.md) exactly.
The original teacher logits must match the decoded cache per recording.

Each completed run atomically publishes `test.npz`, `test.json` and
`metrics.json` in `evaluations/challenge/<variant>/`. Repeating the command
verifies hashes and reuses the completed run without requesting a device.
`challenge.read(root, variant)` checks the original comparison, selection,
cache manifests and both test files before returning the saved metrics.
[Cue timing](cue_timing.md) uses the same checks.
Each cue must belong to its own perspective and every labelled step must
have exactly 1 cue. Summary tables require the same denominator, recording
count and teacher hit totals across all variants. `challenge.summary(root)`
recomputes the cue scores for all 10 variants. The notebook's research
wrapper writes its display blocks to `evaluations/challenge/summary.json`
and `evaluations/challenge/report.md`.

Each group in `metrics.json` gives the cue denominator, contributing
conversation count and exact hits by raw teacher, decoded teacher and
student. Each qualifying cue contributes 1 step, and off-class predictions
are errors. The 4 annotation subtypes roll up to class 3 (interruptions),
class 4 (backchannels), and all qualifying cues. Missing support gives
zero counts and null rates.

The paired comparisons use the same [conversation bootstrap](independent.md)
draws for all outcomes and models. Scoring reads the trace once, checks
the recording pairs and decoded targets, then draws directly from the
challenge strata. Each draw samples 12 conversations
with replacement within each of the 2 selection strata and keeps their
microphone perspectives together. Displayed intervals estimate student
accuracy minus each reference in proportions. With fewer than 3 contributing
conversations the challenge omits intervals. The comparisons describe
the selected cues. They cannot establish overall stream quality, false
stop rates, or performance on endpoint detection.
