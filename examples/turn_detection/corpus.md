# Clean otoSpeech conversations

Use the gated [otoSpeech full-duplex task-oriented 20h dataset](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-task-oriented-20h)
by otoearth, released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The preparation step resamples the original recordings and derives a
playback flag. Keep the attribution and change description with the results.

Pass the local paths of the downloaded, uncompressed training tar shards
and an empty cache location in Colab. Supply the FLAC decoder from the
notebook. SciPy provides the causal anti-alias filter.

```python
import io
import soundfile as sf
from examples.turn_detection import corpus

def decode(payload):
    return sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)

manifest = corpus.prepare(shards, raw, decode)
print(manifest["split_counts"], manifest["shared_speakers"])
```

The first pass groups sessions by connected speakers. If fewer than 3
groups exist, the default groups every recording of a channel 0 speaker
in one split. Each split gets at least 3 microphone speakers when there
are 9 or more. With fewer speakers the minimum is one third of the
speaker count, rounded down. The assignment minimizes deviations from
10% of conversations in each holdout. Among equal counts it minimizes
extra split memberships of speakers and unordered pairs.
Each shared speaker or pair can add at most 2 memberships across 3 splits.
The solver weights a tenth of a session above that combined maximum.

The second pass decodes one stereo recording at a time. No archive
member is extracted to disk.

A one-sided 97-tap FIR filters 48 kHz stereo before decimation to 16 kHz.
Both channels retain the 1 ms delay. Each `<split>/<session>.npz` stores
channel 0 as mono float32 `pcm` of length `5120 * T + 240`, with a 15 ms
tail for the final spectral window. No partial step or filter tail is
padded. Set `reverse=True` to also write channel 1 as
`<session>--1.npz` in the same split. Both voices then enter the model.
If connected speakers preclude 3 splits in this mode, keep unordered
pairs together where possible, then use whole sessions.

Review `microphone_counts` and `shared_microphones` in the manifest.
The broader `shared_speakers` includes playback participants, whose
channel supplies only an activity bit in the default mode. The
`shared_pairs` list reports pairs spanning more than one split.

`playing` holds T booleans. Two adjacent 20 ms frames on the opposite
channel must exceed the adaptive RMS threshold within a 320 ms interval.
The threshold uses quiet frames in the current and previous 31 intervals,
with a 10 dB margin and limits of 0.0025 and 0.016 full scale. Playback
is a proxy for assistant activity. It supplies no human state labels.

Treat the manifest as the completion marker. `tests/examples/test_turn_corpus.py`
covers the split, safe archive handling, causal alignment and role reversal.

## Reassign existing recordings

Call `corpus.repartition(raw, destination)` on the Colab runtime to
apply the current assignment to an existing raw cache. Supply a fresh
sibling path on the same local filesystem. The function writes a new
manifest and hardlinks the original NPZ files. Keep both trees immutable.
Use fresh teacher and feature directories because the split path enters
each session's cache identity.

## Independent evaluations

The [extra data driver](extra_corpora.md) reuses `corpus.members`,
`speaker_ids`, `resample` and `playback`. All sources use
`corpus.step_count` to count complete intervals after reserving the
240-sample tail. For 44.1 kHz processed stereo,
the resampler uses a 160/441 polyphase conversion with the same 7 kHz
cutoff and 1 ms causal delay as the 48 kHz path.
