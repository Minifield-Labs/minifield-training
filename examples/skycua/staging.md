# Stage d1 and SkyCUA on the training VM

Use the GitHub checkout and its Python 3.12 environment with the training
package and JAX installed. Use a dedicated directory on the VM with at least
70 GB free for inputs. Reserve additional space for checkpoints and caches.

```sh
python -m examples.skycua.stage --root "$HOME/sky" --workers 8
```

For standalone prediction, add `--model-only`. This selects only the 5
base files and skips all dataset downloads.

The command streams public files without credentials. It limits parallel
transfers to 8 by default. Use 1 to 32 workers. It checks SHA-256 before
each atomic rename. A transfer can take up to 6 attempts. Rerun the same
command after an interruption. It verifies and reuses complete files. A
digest mismatch on an existing file stops staging and preserves the file.

The [dataset revision](https://huggingface.co/datasets/Accio-Lab/SkyCUA-Data/tree/947aec8c8a281b99d400b338896d17f8aff143b2)
supplies the pinned `data/SHA256SUMS` and these inputs.

- `data/{grounding,action,handoff,collaboration}/{train,validation}.jsonl`
- `data/collaboration/compile.jsonl` for the collaboration index
- `data/media/00.zip` through `data/media/ff.zip`, kept intact

The [base model](../../src/minifield_training/models/d1_omni/pretrained.py)
supplies `model/model.safetensors`, `model/config.json`, `model/tokenizer.json`,
`model/tokenizer_config.json` and `model/processor_config.json`.

`READY shards=16` means the model, labels and first 16 ZIP files are ready.
`COMPLETE shards=256` confirms the complete selection. For an initial subset,
use `--limit-shards 16` to stop after `0f.zip` or `--limit-shards 0` for just
the model and labels. A subset includes only images whose digest starts
with a staged ZIP prefix. The label files always cover the full splits.
