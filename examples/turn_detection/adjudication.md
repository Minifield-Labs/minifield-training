# Blind held-out review

Keep the review packet, recordings and annotations in private storage.
Choose the sampling seed and window count before seeing model results.
Use a fresh directory for each reviewer.

```sh
python -m examples.turn_detection.adjudicate packet \
  --raw "$RAW" --directory "$PACKET" --windows 8 --seed 43
```

The sampler uses only the test split, including each saved perspective.
It samples up to 8 nonoverlapping 5.12-second target windows per session.
The last window may be shorter. Each WAV includes up to 2.56 seconds of
context on either side and the final 15 ms of feature overlap. The first
channel is the microphone. A second channel contains the original playback
audio when the reverse perspective exists. For a single perspective, the
CSV preserves playback activity and the WAV contains the microphone alone.

## Listening

Review only the WAVs and `labels.csv` under `review/`. Each row starts
at `start_ms` within its clip and covers 320 ms. A 1 in `playing` marks
assistant playback. Edit only the `state` column on rows with `score=1`.
Leave uncertain decisions blank. Keep all rows in order.

| State | Meaning at the end of the interval |
| --- | --- |
| silent | No active speech or turn event |
| speaking | The user continues speaking |
| third_party | Another voice speaks in the background |
| take_turn | The user starts a turn or interrupts |
| acknowledge | A brief response lets playback continue |
| eager_end | The user may have finished |
| resumed | The user continues after a possible end |
| confirmed_end | The user has finished |

Mark events on the interval where they occur. Use surrounding audio to
distinguish a pause from a completed turn. Keep all predictions hidden
until the annotations are final.

## Comparison

After validation selects the adapter, run the held-out test once. Supply
the resulting trace and a reviewer identifier. Declare `human` only for
independent human judgements. Use `machine` or `synthetic` for other sources.

```sh
python -m examples.turn_detection.adjudicate score \
  --directory "$PACKET" --trace "$RUN/evaluations/adapted-test.npz" \
  --reviewer "$REVIEWER" --source human > "$PACKET/results.json"
```

The report records the declared source and file hashes. It checks session
order, lengths, clip checksums, playback flags and row timestamps. It ignores all embedded
labels. Both models receive identical reviewed intervals. Missing coverage
appears as requested versus labelled steps, missing classes and null rates
for empty denominators. An entirely empty review produces no model metrics.

[Raw event counts](evaluation.md) use exact onset intervals. A missing
previous label excludes the following transition. Interruption misses use
actual interruptions as denominator. False interruption share uses predicted
interruptions. Both require playback. Acknowledgement errors count playback
acknowledgement steps scored as interruptions. Premature end rate divides
premature confirmations by steps marked speaking, taking a turn, resuming or
tentatively finished. Resumption recall counts correctly matched resumptions.
These describe the sampled windows. Report session coverage and represented
states alongside the rates.
