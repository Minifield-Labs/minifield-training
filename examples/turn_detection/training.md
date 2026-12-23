# Training d1 on turn states

## Session cache

Pass a local cache directory with `train/`, `validation/` and `test/`
subdirectories. Each `<session>.npz` contains aligned arrays. Use distinct
session IDs across splits. Group both perspectives from the same conversation
in one split before writing caches.

| Array | Shape | Storage |
| --- | --- | --- |
| audio | T × 4 × 768 | FP16 or FP32 pre-projector features |
| playing | T | Boolean playback flag |
| logits | T × 8 | FP32 raw teacher logits |
| labels | T | Optional signed human class IDs, -1 for missing |

Each step covers 320 ms. The dense batch strategy pads partial rows on
the right. Each window includes prior intervals as context. Only fresh
intervals count toward training and evaluation. `tests/examples/test_turn_data.py`
checks alignment, replay and split IDs.
