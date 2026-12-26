# Private full-corpus training pool

Run the data stage in the Colab data environment. Mount the existing
`MyDrive/Minifield/LFM-Turn-Detection` experiment and use the notebook's
standard input path for the Hugging Face read token. Keep the token
out of arguments, environment variables and logs. Staging failures
report the exception type and omit request details.

```python
from google.colab import userdata

run("-m", "examples.turn_detection.all_corpora", "--root", ROOT,
    "--sources", "all", private_input=userdata.get("HF_TOKEN"))
```

Use `--max-batches 1` to stage the first shard. The limit is an absolute
prefix across the entire plan. Remove it to resume from completed batches.
The first 85 batches cover the 3 CC BY sources. Batch 86 begins the
separate research corpus. A partial scan never publishes a training
manifest. For a separate 3-source publication choose `--sources cc-by`.

## Inputs

Use all 4 sources only for private research under the approved access
terms. Keep attribution and the preprocessing description with derivatives.

| Source by otoearth | Pin | Batches | Recorded terms |
| --- | --- | ---: | --- |
| [Task-oriented 20h](corpus.md) | `1a575fae19e8d6c4ccbe1a3a315fcaa11c352ce0` | 13 | CC BY 4.0 |
| [Processed 141h](extra_corpora.md) | `4317d8e3c84347d38bfe4afda86002c6cb4bad28` | 61 | CC BY 4.0 |
| [Task-oriented v2](extra_corpora.md) | `352cd782f344d3ddc05e248cd6f71e07bca1715e` | 11 | CC BY 4.0 |
| [Turn 104h](extra_corpora.md) | `928cf987c9f81756850e039d6ceb599fdb1c340f` | 105 | oto Speech License v1.0 |

Use the original raw manifest and both independent and challenge raw
manifests with the pinned probe. The driver scans each WebDataset archive
in a fresh Colab temporary folder. Turn batches contain 4 tasks each.
The original stereo files supply both perspectives even for the 20h
source, which originally retained only one microphone. The 24 expansion
pairs are already included in the processed inventory. Never append them
a second time.

## Exclusions and aliases

Each source recording keeps its ordered channel identities. One match
to a frozen validation, test, independent or challenge unordered pair
excludes the recording. Held-out source identities and actor assignments
must still match the scan. In CC BY mode only, the existing turn holdout
streams supply exclusion fingerprints from the private evaluation cache.

The resolver groups tar keys, session IDs and turn task IDs using hashes
of both the original and lowercased identifiers. It also links exact 16 kHz channel hashes independent of channel
order. An extra conservative screen flags gain changes and small trims
by correlating normalized 1-second log RMS envelopes of the louder sample
across both channels. It requires 60 complete seconds, at least 2 dB
variation, lengths within 2 seconds and correlation at least 0.90.
Every member of a linked group inherits any held-out exclusion. Otherwise
the first source in table order supplies one stream pair. Batch order
then hashed recording name breaks ties. Distinct recordings by the same
training pair remain eligible. These checks can miss excerpts or heavily
edited releases. The envelope screen can also group similar recordings.

The manifest counts held-out speaker ID overlaps independently from
pair exclusions. Different releases can use different speaker namespaces.
Only IDs support the speaker counts.

## Resume and outputs

`datasets/all` holds the 4-source plan. The CC BY plan has its own
`datasets/all-cc-by` root. Each completed `staging/<batch>/batch.json`
binds the pinned items, source, exclusion plan and per-stream SHA-256
digests. Intake and [provisional labeling](prelabel.md) both check that
receipt against the same planned request before reusing the batch.
An interrupted batch can be retried. Eligible files move into
`raw/train` on the same Drive. An interruption during publication resumes
from files already in place. Verification checks every published digest
and filename before writing `raw/manifest.json`. Excluded aliases stay
outside the training tree. The manifest keeps source manifest hashes
in `exclusions` and per-recording decisions in `excluded_recordings`.
A rerun checks the completed inventory. The cache launcher checks the plan,
source pins, exclusions and declared files first. It screens retained IDs,
aliases and unordered speaker pairs against the frozen holdouts again,
then verifies each recording’s SHA-256 as it reads it.

Use `raw` with the [full cache stage](all_cache.md) in `tpu-all-cache`.
The manifest maps each training session to 2 stems,
its source, speaker hashes, interval counts and partner playback counts.
Each NPZ contains causal 16 kHz float32 mono PCM with a 240-sample tail
and boolean playback flags. Training uses teacher supervision. Sparse
human cue labels remain in the existing evaluation trees.

All original held-out files stay in their original locations. Training
and evaluation consumers should reference their respective frozen roots.
