# Additional processed speech for training

Use the Colab data environment after completing the original 20h cache,
[independent sample](extra_corpora.md) and [challenge](challenge.md).
The input root is the mounted experiment directory. Pass the Hugging Face
read token from Colab Secrets through the subprocess's standard input.

```sh
python -m examples.turn_detection.expansion --root "$ROOT" --count 24 --seed 61
```

The sampler takes its exact repository revision and shard inventory from
`datasets/independent/probe.json`. It hashes the original session and
speaker IDs from every split in `datasets/raw/manifest.json`. It adds
the hashes from both held-out raw manifests, verifies their provenance
and rejects any candidate with a matching recording or either speaker.
Speaker separation is by ID. A person can have different IDs across
releases. Before publication the sampler also compares SHA-256 digests
of the 16 kHz mono PCM arrays against every original validation and test
stream and every independent and challenge stream. An exact duplicate
aborts publication. The manifest records the number of streams checked.
This check covers complete, byte-identical streams. Trimming or a different
resampling recipe can change the digest.

The sampler visits shards in seeded order and takes up to 4 eligible
recordings per download, favoring speakers unseen in earlier shards. A recording and an unordered pair can each enter training
once. A speaker can recur with a new partner within this training set.
An incomplete quota aborts publication.

Each conversation supplies 2 training perspectives in
`datasets/expansion/raw/train/`. Each file contains 16 kHz mono PCM,
a partner playback flag per 320 ms interval and an all -1 label vector.
Both channels use the same causal resampling and 15 ms overlap as the
original sample. The manifest records the seed, revision, exclusion
digests, selected IDs as hashes, shard paths, playback counts, total
perspective steps and file checksums. A rerun verifies the published
cache. Keep it separate from validation and test data.

The source is otoearth’s [otoSpeech full-duplex processed 141h](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-processed-141h),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Keep this attribution and the description of resampling, channel splitting
and playback flag generation with derived artifacts.

## Build the expanded training caches

Run the teacher, frozen feature and full mel cache stages with
`--train-only` under `$ROOT/datasets/expansion`. Keep the original
teacher in `$ROOT/teacher-labels` and the new labels in
`$ROOT/datasets/expansion/teacher-labels`. Use the same teacher pin
and encoder recipe for both sets.

```sh
python -m examples.turn_detection.combine --root "$ROOT" --output /content/expanded
```

Use a fresh scratch path outside the experiment. The command checks
the expansion exclusions, input manifests, raw file digests for both sets and
training targets, then stages copies in `features` and `full`. Only
the training split gains records. The original validation and test files
retain their exact bytes and checksums. A recording stem shared across
any splits stops publication.

Point the regular training reader at `/content/expanded/features`
or `/content/expanded/full` for the matching mode. The scratch
`inputs.json` records digests of all 8 input manifests. Running the
command again verifies the existing output. Use a new path to rebuild
from the mounted caches after an input change or scratch corruption.
