# Training order and replay

`schedule.build(corpus.train, size, seed)` uses the admitted rows in
[the corpus](records.md). Each phase shuffles its own rows with a private
seeded generator and visits each one once. The order is grounding, action,
handoff and collaboration. Earlier phases never see a later phase's rows.

Each phase after grounding adds 12% of its fresh count, rounded to the
nearest row. A phase with 1,000 new examples therefore trains on 1,120
examples. Earlier phases supply replay in proportion to their original
admitted sizes. The scheduler rounds cumulative quotas so they sum to the
requested count. Sampling exhausts a pool before selecting a row again.
The scheduler shuffles the selected examples and places them midway through
evenly spaced segments of the fresh examples before grouping by orientation.

`schedule.batches(stage, rows, size)` skips replay for evaluation. Training
and evaluation both keep separate batches for portrait and landscape
screenshots. Square screenshots go with landscape. Full batches come out
as they fill, preserving row order within each orientation. The global
order can change. `step.portrait` selects the [resize dimensions](loader.md).

Each phase pads its remaining batches in order of the first unbatched row,
repeating the last row in each batch. Only `step.rows[:step.valid]` contribute
to loss and metrics. Training counts include replay.

To [resume](checkpoints.md), rebuild the schedule with the same input order,
Python version, seed, replay rate and batch size. The count of completed
updates is the index of the next step.
