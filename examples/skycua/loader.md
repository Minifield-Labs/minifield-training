# SkyCUA host batches

Pass the scheduled steps, staged `data/` directory and tokenizer to
`loader.stream(steps, root, tokenizer, length, height, width, workers)`.
Keep the tokenizer unchanged until the stream closes. Use
`contextlib.closing` around the stream when a loop can stop early.

Each batch contains the [packed labels and token IDs](batch.md),
RGB uint8 `pixels` and a boolean `valid` vector. Only the first `step.valid`
rows contribute to training. The [scheduler](schedule.md) groups screenshots
by orientation. Landscape and square batches have shape
`[batch, height, width, 3]`. Portrait batches swap the dimensions to
`[batch, width, height, 3]`.

The producer schedules image reads and tokenizes on one thread. It can
queue 3 batches and prepare 1 more. Both orientations share the tokenizer
and worker pool. Both orientations share
one [image reader](images.md) with up to 256 open archives and 256 MiB
of resized pixels per stream. Training and a concurrent validation stream
hold up to 512 cached archives together. Reads return in scheduled order.
Closing the stream stops the producer, cancels queued work, waits for
active reads and closes the archives.
