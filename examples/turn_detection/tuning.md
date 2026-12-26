# Additional LoRA trials

Run from the pinned Colab checkout after publishing the main comparison
and interruption challenge. Use a single TPU. The launcher checks files
and invokes the [trainer](training.md) in a child process per run. Each
child checks the requested accelerator before loading the model.

```sh
python -m examples.turn_detection.tuning --root "$ROOT" --revision "$REVISION" \
  --trial attention64 --trial conv64 --trial lr32
python -m examples.turn_detection.tuning --root "$ROOT" --revision "$REVISION" \
  --trial all128 --probe-only
python -m examples.turn_detection.tuning --root "$ROOT" --revision "$REVISION" \
  --trial all128
```

Each named trial uses B's seed 43, 1 row, 1 microbatch, 32 scored intervals
and 8 intervals of context, 3 epochs and a peak learning rate of 1e-4
unless specified. Save every 1,000 updates and at all epoch boundaries.
B used a 250-update checkpoint interval. The optimizer schedule and
validation cadence depend on epoch size.

| Trial | Change from B | Trainable parameters |
| --- | --- | ---: |
| attention64 | Rank 64 attention and projector | 9,814,016 |
| conv64 | Rank 64 convolution and projector | 10,665,984 |
| all128 | Rank 128, all original projections | 40,075,264 |
| all256 | Rank 256, all original projections | 80,150,528 |
| lr32 | Peak LR 5e-5 | 10,018,816 |
| rare32 | Add up to 20% rare windows | 10,018,816 |
| expanded32 | Supplementary recordings | 10,018,816 |
| expanded-rare32 | Supplementary recordings and up to 20% rare windows | 10,018,816 |

The rank, placement and LR trials match B's update schedule. The last
3 trials measure the combined effect of changed exposure and more
updates. The sampler preserves original windows and the trainer selects
only complete epochs. Each report records planned updates and the selected
step. Use [paired validation](validation.md) to inspect changes per state
and per conversation.

For expanded trials first prepare the [additional cohort](expansion.md)
and combined caches. Pass the disjoint scratch directory containing
`features/`, `full/` and `inputs.json`. The launcher verifies it once
against both source inventories.

```sh
python -m examples.turn_detection.tuning --root "$ROOT" --revision "$REVISION" \
  --trial rare32 --trial expanded32 --trial expanded-rare32 \
  --combined /content/expanded
```

## Probe, resume and verify

`--probe-only` runs the first 2 updates of each fresh trial. Inspect
`checkpoints/tuning/<trial>/events.jsonl` for per-device allocator peaks
and limits before choosing a larger rank. Missing counters are null.
At rank 256 each checkpoint takes about 918 MiB before metadata.
A normal invocation probes fresh ranks 128 and 256 automatically, then
resumes immediately. Other ranks start uninterrupted. A step with a checkpoint
manifest prevents a second probe. Probe mode leaves reporting to a
normal run, even when an adapter already exists.

The trainer reloads the selected export and checks each tensor before
emitting the selection event. The launcher verifies B and each selected
bundle, checks the source model pin, settings and cache digest, then
compares only the selected validation traces. The cache digest covers
the canonical JSON of the verified feature manifest. The ordinary trainer still
admits all 3 cache splits. No trial requests held-out scoring.

Each trial's `trial.json` binds its original checkout, B descriptor and
validation digest, data and settings. Resume partial training at that
commit until the trainer records a selection event matching the exported
step. Later checkouts can recheck published trials. The launcher
recomputes the comparison and rejects a changed result. Preserve
`evaluations/tuning/<trial>.json` and the corresponding checkpoint
directory with its event log, validation traces and adapter.
Validation trace paths are relative to `--root`. A different Drive mount
can verify the same receipt without rewriting it.

Use `--verify-only` to check completed trials without starting a training
process or writing trial records. Expanded trials verify both scratch
caches in place. Rebuild a missing cache with [combine](expansion.md).
The [finalist stage](finalist.md) uses this check before ranking trials.
