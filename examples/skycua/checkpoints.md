# SkyCUA checkpoints

Call `persist.save(root, step, state, identity, destination)` after an update.
The step counts completed updates across the whole run. It determines the
next input batch under the deterministic shuffle. Use a separate directory
and cloud prefix for each recipe. Keep the same identity on resume,
including the model and data revisions, stage order, seed, batching, and
optimizer settings.

Each immutable `step-XXXXXXXX/` directory has 3 files.

- `params.safetensors` holds the policy tensors under the original flat
  parameter names. Retain the pinned frozen base for inference.
  [Full-weight runs](continuation.md) also store the packed FP32 text,
  image and merger weights with a `backbone.` prefix. The original
  low-rank factors stay in the policy.
- `optimizer.safetensors` holds the Optax leaves, including moments and
  counters. Full-weight runs include Adafactor row and column moments.
  A fresh optimizer template supplies the container types.
- `manifest.json` records the step, recipe, optimizer structure fingerprint
  and SHA-256 of both files. Each tensor file also binds the step and recipe
  in its metadata.

For [standalone prediction](README.md#predict-one-decision), use
`persist.adapter(directory)` with the manifest and parameters. It checks
the parameter digest and the embedded snapshot identity. The predictor
also checks the pinned base revision, tokenizer layout and parameter
names, shapes, dtypes and finiteness. Only a full snapshot can resume
training.

The local writer checks finiteness and stages a whole directory before
renaming it. A second save at the same step raises `FileExistsError`.

Set `destination` to a private `gs://bucket/run/checkpoints` prefix to mirror
each step. The uploader uses the VM's gcloud identity, skips overwrites,
and checks object sizes and Cloud Storage MD5 values before publishing
the manifest. It compares the uploaded manifest byte for byte. Wait for
the manifest before using a remote step. Each command allows 4 attempts.
If a mirror fails, the local step remains complete. Retry with
`persist.publish(directory, destination)`. A conflicting object stops
publication.

For recovery, copy one complete step directory with its original name to
the training VM. Initialize the original model and optimizer layout. Call
`step, state = persist.restore(directory, template, identity)`, where the
template and state both contain `params` and `opt`. Restore verifies the
identity, directory inventory, hashes, optimizer layout, keys, shapes,
dtypes and finite values. Resume at the next unread batch.
