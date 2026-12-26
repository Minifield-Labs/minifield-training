# Independent otoSpeech evaluation

Run this stage in the Colab data environment. Keep the token in Colab
Secrets. Supply it through the child process's standard input and leave
`HF_TOKEN` out of the environment and command line.

```sh
python -m examples.turn_detection.extra_corpora probe --output "$EXTRA"
```

The probe records exact revisions and shard or task inventories in
`$EXTRA/probe.json`. It reads one WebDataset shard per audio collection
and one task's metadata and both annotation tracks from the turn corpus
in temporary Colab storage. Reports omit transcripts and profile values.
The metadata request and each download use the same pinned revision. The
probe checks the returned commit before reading any source files.

| Source | Revision |
| --- | --- |
| processed 141h | `4317d8e3c84347d38bfe4afda86002c6cb4bad28` |
| turn 104h | `928cf987c9f81756850e039d6ceb599fdb1c340f` |
| task-oriented v2 | `352cd782f344d3ddc05e248cd6f71e07bca1715e` |

If a fresh probe records an access or revision error, resolve the source
issue and run the same probe again. With only `probe.json` in the output
folder, retries fetch just the failed sources. A successful report stays
byte-identical on reruns. Sampling requires all 3 sources. If the folder
contains downstream artifacts and the report is missing or incomplete,
or its revisions differ, preserve that folder and use a fresh output root.

## Sources

- otoearth, [processed 141h](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-processed-141h)
  and [task-oriented v2](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-task-oriented-v2),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve
  attribution and describe resampling and derived playback flags.
- otoearth, [turn 104h](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-turn-104h),
  oto Speech License v1.0. Use only under approved research access.
  Keep the recordings and derived files private. The corpus provides
  1 annotation track per speaker. Preserve its event vocabulary when
  reporting per-category outcomes.

## Sampling and scoring

```sh
python -m examples.turn_detection.extra_corpora sample --output "$EXTRA" \
  --raw "$RAW" --count 12 --seed 43
```

The driver chooses up to 12 recordings per source, in a
seeded order, before any model scores are available. It spreads requests
over the available WebDataset shards. To smoke test short prefixes,
set `--seconds 120` and choose a separate root for the complete run.

The original 20h manifest excludes previously seen recording IDs and
unordered speaker pairs. Both channels stay together, and each pair can
enter the external set only once. For WebDataset records, unseen speakers
take priority within each shard. The manifest records exact ID overlap
with 20h participants, the source revision and selection counts. Different
ID namespaces or reprocessed releases can hide overlap. Avoid claiming
speaker independence from an absence of matching IDs.

Use `$EXTRA/raw` as the raw directory with
[the evaluation-only pipeline](prepare.md#evaluation-only-caches).
Keep `teacher-labels`, `features`, `upper` and `full` under that same
separate root. Report by corpus and keep both roles together when
estimating uncertainty. The teacher and student receive the same
16 kHz microphone waveform plus partner playback proxy. WebDataset
recordings have no human turn labels. Report teacher agreement separately.

For the annotated corpus the driver retains timing and event names,
discarding words. It maps competitive and cooperative floor-taking
interruptions to class 3, and acknowledgement and continuer backchannels
to class 4. It checks the 320 ms onset interval and the next interval only.
Choose the earliest interval with active playback, no other cue from
that annotation track and enough overlap. Later partner audio may be
a new backchannel after yielding. Require at least half the shorter of the
cue length and a step. Shift both cue boundaries by the resampler's
1 ms delay. The end is exclusive, so a cue ending at 319 ms before the
shift leaves the step starting at 320 ms clear. Other steps
remain unscored (-1), including ambiguous reactions and non-floor-taking
interruptions. The manifest records the chosen step or null for each
candidate cue.

Compare both models on these same sparse steps. Report class support,
recall, confusion between classes 3 and 4, and predictions outside both
classes. These labels provide no independent endpoint, silence or
onset-latency measurement.

## Realign a previously sampled cache

Before examining model results, run this in the Colab data environment
with the same standard input credential as the sample stage.

```sh
python -m examples.turn_detection.extra_corpora realign --output "$EXTRA"
```

The command reuses the original session list, speaker order and playback
flags. It downloads only the 2 pinned SRT tracks per turn recording into
temporary storage. This restores the competing cues needed for ambiguity
checks. It verifies that candidate names and boundaries match the sampled
manifest. The original NPZ files and manifests stay untouched.

`onsets/labels.json` stores per-perspective cue timings and corrected step
choices. `onsets/manifest.json` records SHA-256 digests for the original
manifest, probe, raw files and corrected label file. The raw hashes start
at realignment. The older sample manifest didn't record per-file hashes.
Rerunning the command verifies these files and skips the download.

`supported` and `selected` count candidate and selected cues by annotation
name. `class_before` and `class_after` give support by class. `added`,
`moved` and `dropped` count cues. `late_removed` includes every former
selection beyond the second interval, including moves to an earlier
interval. `changed_steps` compares dense label vectors, so a move can
change 2 steps.

Use `extra_corpora.onsets(output)` to obtain a dictionary keyed by
perspective ID, with one int32 class vector per full session. Apply
these vectors to the test timeline before scoring. The loader verifies
the label checksum and binding to the probe and sample manifest on each
call. Pass `verify_raw=True` to rehash every original NPZ too.

## Count interruption cues before sampling more audio

Run this on the Colab data runtime after sampling, with the same token
on standard input. The scanner reads both speakers' `annotation_a.srt`
tracks for every turn task in the pinned probe. It skips audio and
metadata downloads. Only label names and counts survive the temporary
SRT cache.

```sh
python -m examples.turn_detection.extra_corpora inventory --output "$EXTRA"
```

Each completed pair writes one file under `$EXTRA/inventory/tasks/`.
Rerun the command to resume. The scanner checks the item and revision,
paces requests serially and retries only HTTP 429, up to 4 attempts
per track. It waits the number of seconds in `Retry-After` (at least 1)
or 300 seconds if the header is missing or nonnumeric.

`inventory/summary.json` records the revision and hashes of the probe
and raw manifest. `all`, `current` and `remaining` each contain the task
count, exact label counts and totals for the 4 supported cue types.
`current` uses the sampled turn IDs (12 in the initial evaluation).
`related_labels` flags unmatched names containing similar terms for
manual review. Only exact matches contribute to the totals.

`ranking` lists unsampled tasks with floor-taking cues, ordered by
combined competitive and cooperative count, then task ID. These are
raw counts across complete recordings. Playback and onset filters can
reduce eligible support. Check speaker pairs before sampling and score
any enriched set separately from the seeded sample.

## Separate interruption challenge

After the inventory finishes, run this in the same Colab data runtime.
Use the same standard input credential and original 20h raw directory.

```sh
python -m examples.turn_detection.extra_corpora challenge --output "$EXTRA" \
  --raw "$RAW" --count 12 --seed 43
```

The sibling `challenge/` directory contains a byte-identical probe and
an evaluation-only cache. The scanner checks the pinned revision, probe,
independent manifest and original manifest. It chooses 12 unsampled tasks
with at least 4 competitive floor-taking interruptions and another 12
with fewer than 4 competitive and at least 8 cooperative interruptions.
Counts cover both annotation tracks before playback or onset filtering.

The sampler rejects prior sessions and unordered actor pairs across both
previous datasets. It alternates strata, starting with competitive, and
removes each chosen pair from both pools. It minimizes the sum of actors
seen in prior data and actors already selected here, breaking ties by
prior overlap and then SHA-256 of `seed:task_id`. This greedy rule allows
repeated speakers when needed. Actor comparisons use hashed IDs.

`selection.json` freezes the choices before audio processing. Each task
uses separate temporary download storage. Rerun the same command to
reuse completed pairs. The two perspectives, cue names, times and onset
steps stay together. The onset sidecar reuses the retained annotations.

Read `raw/manifest.json` under the challenge root. Each session includes
`stratum`. The `challenge` section gives unique, previously seen and
repeated actor counts. Each entry in `challenge.strata` gives the initial
pool size, selected count and IDs, exclusions by ID, supported cue counts
and eligible onset counts by subtype. Report challenge results separately
from the original seeded sample. The enrichment changes cue prevalence.
