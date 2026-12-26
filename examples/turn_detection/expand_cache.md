# Cache the expanded training set

Run the [processed speech sample](expansion.md) in the Colab data
environment first. Keep the same pinned checkout for TPU preparation.
The notebook's TPU research environment includes the audio preprocessing
dependencies. Run the following after the wheel and platform preflight.

```python
run("-m", "examples.turn_detection.expand_cache",
    "--root", ROOT, "--runtime-sha256", RUNTIME_SHA256,
    "--output", "/content/expanded")
```

The mounted experiment root is
`/content/drive/MyDrive/Minifield/LFM-Turn-Detection`. The driver checks
the teacher manifest and runtime pins against the original training cache
and verifies the sampled recordings against the held-out exclusions.
It starts a fresh process for each stage. Every added recording uses
the training split.

1. The existing TPU teacher loader verifies the archive and runs parity.
   Its report and supervision go in `datasets/expansion/teacher-labels`.
2. The d1 encoder loads the same pinned weights from `models/d1-omni`
   as the original run. It writes `datasets/expansion/features`.
3. The encoder comparison checks frozen features before publishing
   `datasets/expansion/upper` and `datasets/expansion/full`.
4. The [combined cache builder](expansion.md#build-the-expanded-training-caches)
   verifies source hashes and supervision, then creates
   `/content/expanded/features` and `/content/expanded/full` for tuning
   with `--combined /content/expanded`.

Repeat the command after a runtime restart. Completed stages with their
manifests stay on Drive. A missing teacher parity report reruns the teacher
loader. A missing upper or full manifest reruns the paired conversion.
Both the original and expansion inventories are checked again
when rebuilding or reusing scratch. Both the driver and the combined
cache builder reject a symlink destination or any overlap between the
resolved experiment and scratch directories.

The final line counts teacher argmax and decoded states in ID order 0
through 7 across both perspectives of the new training conversations.
Check interruption (3), acknowledgement (4) and resumption (6) counts
before choosing a training weighting scheme. These are 320 ms intervals.
Consecutive frames can belong to one event. Keep every held-out conversation
and its original evaluation weighting for comparisons.
