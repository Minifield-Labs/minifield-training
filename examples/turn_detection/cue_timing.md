# Exploratory playback cue timing

Use the pinned Colab training environment with `JAX_PLATFORMS=cpu`. All reads stay
in the mounted experiment. The models and raw recordings stay closed.

```sh
python -m examples.turn_detection.cue_timing --root "$ROOT"
```

The default run reads all 10 comparison `external.npz` and challenge
`test.npz` files. For a subset add `--cohort independent` or
`--cohort challenge` and repeat `--variant B` with each desired variant.
Results go to `evaluations/cue-timing/<cohort>/all.json` or a separate
file named for the requested variants. Each primary trace must still match
its checkpoint descriptor and the saved [comparison](paired_external.md)
or [challenge](challenge.md) inputs. Registered metrics remain unchanged.

Request the frozen tuning finalist explicitly. This example pairs its
native and INT4 QAT exports with B on both cohorts.

```sh
python -m examples.turn_detection.cue_timing --root "$ROOT" \
  --variant B --variant finalist-native --variant finalist-qat-int4
```

The other choices are `finalist-bf16` and `finalist-int4`. For each
requested export, the reader verifies the frozen selection, recorded
input digests and output inventory in `evaluations/tuning/finalist/<variant>`.
The two traces there are `independent.npz` and `challenge.npz`. The
primary deadline and matching rules are shared across all models.
Explicit requests write a separate result and leave `all.json` intact.
For a [named full run](all_eval.md), use `--variant "full-all-$ALL_RUN"`
after its evaluation receipt has been published. Requests including a
named full run write `variants-<sha256>.json`. The digest covers the sorted
list of distinct variant names encoded as compact UTF-8 JSON. This keeps
hyphens inside a run name distinct from boundaries between names.

## Scoring

The primary exploratory deadline is **+3**. It ends 960 ms after the
selected 320 ms cue interval. The deadline was fixed after observing
teacher lag on the independent sample. Each curve reports cumulative
counts for deadlines +0, +1, +2, +3 and +4. The anchor is the published
playback-aligned onset interval, which can fall one interval after the
original subtitle onset.

For each eligible human cue, take the first transition into take-turn
(3) or acknowledgement (4) starting at the anchor. Each playback segment
starts fresh because the assistant can only be interrupted during playback.
A state carried into a new playback segment becomes actionable on its first
interval. A held call counts once. A wrong first call stays wrong
if the model changes its mind. Windows end before the next eligible cue,
the first idle interval or the end of that perspective, whichever comes
first. This makes cue windows disjoint. Every cue stays in the denominator.

`correct`, `wrong_stop` (3 on a backchannel), `wrong_ack` (4 on an
interruption) and `missing` sum to the cue count at every deadline.
These are state calls, with no playback actuation. The sparse labels
support cue-conditioned recall. They give no estimate of false stops
outside annotated events.

`exact_frame_correct` scores the state at the original anchor, including
held calls. `already_active` counts anchors where the same 3 or 4 was
active one interval earlier, with playback at both steps. The correct
subset, `already_correct`, explains the difference between exact hits
and event hits at +0. `truncated_at_3` counts anchors with fewer than
4 eligible intervals, even if a call arrived early.

`frame_states` counts each of the 8 states independently at
each lag within the stream. These descriptive histograms include later
cues and playback gaps. Their totals drop at stream ends. A single event
may contribute to several histograms.

`chance_correct` averages over all circular shifts of the model's event
starts among the **same perspective's playing intervals**, including the
identity shift. Each shift leaves cue positions and eligible window lengths
fixed. This preserves the count and order of starts in the playing frames.
A shifted call can come from another playback segment of that perspective.

The pooled `all` group reports `playback_hours` and `onsets_per_hour`
for states 3 and 4. Count both perspectives of all turn-corpus recordings,
including playback outside eligible cue windows and streams with no cues.
A frequent periodic caller can hit many windows by chance.

## Paired comparison

Each student uses the same cue set as the raw teacher argmax and decoded
teacher. `student_only` and `teacher_only` count discordant correct calls.
`delta_at_3` is the student hit fraction minus the teacher hit fraction.
`ci95_at_3` gives the 2.5th and 97.5th percentiles of 2,000 paired
conversation bootstrap draws with seed 43. Draws keep both perspectives
together and preserve challenge sampling quotas by recording stratum.
The [shared sampler](independent.md) processes challenge strata in sorted
order and uses a single stratum for the independent sample.
Empty draws drop out. Intervals require at least 3 contributing
conversations. Speakers can recur across recordings.

As a secondary diagnostic, `adjusted_delta_at_3` subtracts each model's
expected chance hit fraction from its observed fraction before taking the
student minus teacher difference. `adjusted_ci95_at_3` uses the same
paired draws, weighting each cue's exact shift expectation with its
conversation. The unadjusted +3 comparison remains primary.

Read the pooled result alongside the interruption and backchannel groups
and all 4 human subtypes. Sparse competition cues and selection of the
challenge by interruption frequency limit generalization. The curves and
intervals are exploratory, with no adjustment across models or outcomes.
