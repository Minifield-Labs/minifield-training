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

The first pass reads metadata and assigns connected groups of speakers
to the closest feasible 80/10/10 session counts. If fewer than 3 groups
exist, it keeps unordered pairs together where possible, then falls back
to whole conversations. Review every cross-split speaker recorded in
`manifest.json`. The second pass decodes one stereo recording at a time.
No archive member is extracted to disk.

A one-sided 97-tap FIR filters 48 kHz stereo before decimation to 16 kHz.
Both channels retain the 1 ms delay. Each `<split>/<session>.npz` stores
channel 0 as mono float32 `pcm` of length `5120 * T + 240`, with a 15 ms
tail for the final spectral window. No partial step or filter tail is
padded. Set `reverse=True` to also write channel 1 as
`<session>--1.npz` in the same split.

`playing` holds T booleans. Two adjacent 20 ms frames on the opposite
channel must exceed the adaptive RMS threshold within a 320 ms interval.
The threshold uses quiet frames in the current and previous 31 intervals,
with a 10 dB margin and limits of 0.0025 and 0.016 full scale. Playback
is a proxy for assistant activity. It supplies no human state labels.

Treat the manifest as the completion marker. `tests/examples/test_turn_corpus.py`
covers the split, safe archive handling, causal alignment and role reversal.
