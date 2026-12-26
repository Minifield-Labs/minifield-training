# Score a validation-selected challenger

Run after completing the [main comparison](report.md), interruption
[challenge](challenge.md) and the named [trials](tuning.md). Enroll every
trial in the intended comparison in one invocation, in tie-break order.
The following example uses 4 trials.

```sh
python -m examples.turn_detection.finalist --root "$ROOT" --revision "$REVISION" \
  --trial attention64 --trial conv64 --trial expanded32 --trial expanded-rare32 \
  --combined /content/expanded --freeze-only
```

The launcher verifies every completed trial receipt, the selected exports,
the original B through E checkpoint identities and their recorded validation
scores. It compares all validation predictions with A on the same timeline,
including every raw teacher logit, label, playback bit and session boundary.
Cache verification can read split bytes for integrity. Only validation
predictions contribute to selection.

The rule is maximum validation macro F1 against teacher argmax among the
named trials. A through E appear in the ranking for context. The first
enrolled trial wins a tie. The ranking and all validation trace hashes
are fixed in `evaluations/tuning/finalist/selection.json` before scoring.
The original experiment's selection stays intact.

Omit `--freeze-only` to score the selected challenger. Keep the same
ordered trial names, platform and checkout. Any expanded candidate requires
the verified combined scratch cache. If the winner used expanded data,
both native replay and quantization use that cache. The precision CLI
uses the matching mel inventory and its own 1-epoch rank-32 QAT recipe.
Extra training-window copies from the rare-state trial apply only during
the original adapter fitting.

```sh
python -m examples.turn_detection.finalist --root "$ROOT" --revision "$REVISION" \
  --trial attention64 --trial conv64 --trial expanded32 --trial expanded-rare32 \
  --combined /content/expanded --qat
```

## Saved evidence

The default scores native, BF16 and INT4 post-training quantization.
A validation-only precision summary resumes with held-out scoring.
BF16 also requires the merge check before the stage skips scoring.
Add `--qat` for INT4 quantization-aware training in the same invocation or
on a later pass. The first 2 QAT updates form a traced probe. A new process
resumes the same schedule. As in the main precision study, a saved QAT
checkpoint manifest or model directory skips the probe. The launcher
sets a 35 GiB host RSS limit per
child on Linux and accepts a tighter `TURN_MAX_RSS_GIB`.

- `checkpoints/tuning/finalist/precision/` contains the [packed
  exports](precision.md), validation and test traces, BF16 merge check,
  checksums, summaries and optional QAT training checkpoints.
- `evaluations/tuning/finalist/<variant>/metrics.json` contains test replay
  against raw and decoded teacher predictions, transcript routing,
  independent comparisons against both references, annotated challenge
  results and paired changes from B. Native test replay keeps the original
  factors separate. Routing, independent and challenge comparisons use
  merged or reconstructed weights.
- Each variant's `receipt.json` binds the frozen selection, source
  descriptors, cohort manifests and local output checksums. Resume and
  CPU diagnostics check the same file inventory. A native run includes
  the test trace here. Precision runs keep it with the packed export.

These extra experiments revisit the same held-out recordings after the
main study. Report the follow-up separately. The annotated evidence
covers playback interruptions and backchannels.
