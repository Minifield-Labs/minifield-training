# d1-Omni turn detection in Colab

Open the [training notebook](../colab_d1_turn_detection.ipynb) in Colab.
Select a Python 3.12 or 3.13 CPU runtime and run all cells. Its default
`cpu-smoke` stage trains a tiny synthetic model for one update, restores
the checkpoint in a new process, finishes the second update and reloads
the exported adapter. It uses temporary runtime storage.

Each run reinstalls the wheel and compares its Python files with the
pinned checkout. The preflight prints package versions and visible
devices, then runs a small matrix multiply on accelerated stages.
The research launcher leaves the TPU free. Each child process acquires
it for its own stage and releases it when the process exits.

Each TPU stage using real data streams child output to Colab and
`runs/<stage>-<timestamp>.log` on Drive. The log includes the preflight,
progress and errors. Synthetic runs and CPU stages skip the Drive log.
The credential-bearing data download uses a separate input pipe.

The [offline notebook tests](../../tests/examples/test_d1_notebook.py)
exercise all 31 stage choices with synthetic files. For the full-model
pilot and training stages, they run the inline launcher and inspect the
child command before it starts.

## Prepare the experiment

For a fresh run, use the [fixed dataset revisions](extra_corpora.md)
from the published experiment. A completed probe keeps its original bytes.

To switch versions, set `REVISION` in the first cell to a reviewed
40-character lowercase commit hash and rerun all cells. The notebook
fetches that commit directly from GitHub into temporary runtime storage.
It verifies the checkout before moving it into place. On reuse, it
rejects a different commit or local edits and leaves the files intact.

It uses uv 0.11.30 and separate environments
for each runtime type. Only the parity environment inherits
Torch from Colab. Select a runtime with the matching Torch, torchvision
and torchaudio packages. Use a high-memory CPU runtime for FP32 parity.

The persistent root is `MyDrive/Minifield/LFM-Turn-Detection/`. Keep
the private teacher snapshot in `models/teacher/` and the verified JAX
archive at `models/tpu_teacher-<prefix>.zip`. Use the first 12 lowercase
hex digits of `RUNTIME_SHA256` as the prefix. The loader checks all 64.
Include `SHA256SUMS` and every root Python, JSON and safetensors file
listed in the manifest, plus its reference fixtures. Check the notebook
runtime digest against the reviewed archive before labeling. Put
the trusted SHA-256 digest of its checksum manifest in
`teacher-manifest.sha256` as one line of lowercase hex. Store the read
token for the [otoSpeech 20h dataset](corpus.md) in Colab Secrets as
`HF_TOKEN`. Grant this notebook access for the data stage.

Select a stage in the first cell, then run all cells. Change runtime
hardware between stages as listed below. For TPU stages, choose v6e-1.
If it's unavailable, try v5e-1. Run the smoke stages on the selected
hardware before processing the full corpus.

| Stage | Runtime | Result |
| --- | --- | --- |
| `cpu-smoke` | CPU | Synthetic update, resume and adapter round trip |
| `data` | CPU | [Raw conversations](corpus.md) in `datasets/raw` and pinned d1 snapshot in `models/d1-omni` |
| `parity` | CPU | [Torch and JAX comparison](audio.md) in `evaluations/parity` |
| `teacher-smoke` | TPU | Up to 16 intervals from one recording per split in `runs/smoke/teacher-labels` |
| `features-smoke` | TPU | Matching encoder smoke cache in `runs/smoke/features` |
| `teacher` | TPU | [Streaming targets](prepare.md) in `teacher-labels` |
| `features` | TPU | Frozen audio vectors and targets in `datasets/features` |
| `tpu-smoke` | TPU | Synthetic update and restore on the data mesh |
| `tpu-probe` | TPU | Trace up to 2 real updates on the planned schedule |
| `tpu-train` | TPU | Resume the run, validate each epoch and export the selected adapter |
| `tpu-test` | TPU | Compare the selected adapter with the base model on held-out conversations |

The notebook verifies 46/6/6 sessions with 13/3/3 distinct microphone
speakers across train, validation and test. For older raw caches, see
[repartitioning](corpus.md#reassign-existing-recordings). Training checks
that the feature manifest contains exactly the reviewed session paths.

The teacher and feature smoke stages use separate cache directories.
Teacher smoke reports new steps per second including startup and I/O.
Rerun interrupted preparation stages to reuse verified sessions.
The [training guide](training.md) describes the rank-32 recipe and
checkpoint identities. Keep the same device count for probe and resume.
The rank selector changes the adapter size and run directory together.

For the single-rank workflow, `tpu-probe` passes `--trace-phases`.
Check its Drive log to see
which phase was compiling or running if an update stalls. The probe
waits for the device between phases. Measure throughput in `tpu-train`,
which resumes the checkpoint with tracing off.

The last cell reads saved JSON from `evaluations/`. Both `tpu-train` and
`tpu-test` show validation accuracy and macro F1 against the teacher for
the base model and each epoch. Only `tpu-test` shows held-out results,
including per-state F1, matched, missed and extra event starts, false
and premature end steps, and acknowledgements mistaken for interruptions.
Rerun the cell to redisplay these scores without running inference again.

Check `checkpoints/lora/rank-32/events.jsonl`, the `evaluations/`
traces and the `adapter/` export in the same run. Use validation for
rank selection. Run `tpu-test` once on the chosen rank. See
[evaluation](evaluation.md) for the distinction between teacher
agreement and quality against independent human annotations.

## Audio and full-model comparisons

After preparing the 20h feature cache, select `tpu-extend` on one TPU.
The stage checks the original encoder outputs while building the
[upper and full caches](audio.md). It runs D with rank 32 and trainable
upper audio layers, then E with full fine-tuning. Each run starts with a
2-update checkpoint and reloads it in a fresh process. Rerun the stage
after a disconnect to continue from disk. The trainer verifies the cache
and checkpoint identities when it resumes.

The selected artifacts are `checkpoints/upper/rank-32/adapter/` and
`checkpoints/full-sft/selected.json`. Keep the full snapshot referenced by
the latter. This stage uses validation alone. A checkpoint manifest lets the launcher
skip the probe. The launcher skips adapter training for D once the trainer
records the selected step after reloading the adapter.

The `data-probe` and `data-sample` stages read the same Colab secret to
prepare [independent recordings](extra_corpora.md) under
`datasets/independent`. Run them in order. Both use the original 20h
manifest. The sampler requests 12 additional conversations per source
with seed 43. Keep these sessions outside training and model selection.
The probe records source failures by exception type. Unexpected errors
stop the probe before it writes a new report.

## Private full fine-tuning on 4 sources

Use this branch of the experiment for personal research. Keep the source
recordings, derived labels and checkpoints in the private Drive folder.
The [source plan](all_corpora.md) records the 4 revisions, attribution,
usage terms and exclusions. It uses the frozen original split, independent
probe and both external sample manifests.

| Stage | Runtime | Inputs and outputs |
| --- | --- | --- |
| `data-all` | CPU | Scan all 4 sources into `datasets/all` using the existing Colab secret |
| `tpu-all-prelabel` | TPU | Optionally [prepare provisional teacher targets](prelabel.md) for completed source batches |
| `tpu-all-cache` | TPU | Generate teacher targets and mels, then publish `datasets/all/full` with original validation and test entries |
| `tpu-all-pilot` | TPU | Trace 3 updates on the original `datasets/full` in a fresh `runs/full-pilot-r<rows>-<timestamp>` |
| `tpu-all-train` | TPU | Train all layers on `datasets/all/full` in `checkpoints/full-all/<ALL_RUN>` |
| `tpu-all-eval` | TPU | [Compare held-out predictions](all_eval.md) in `evaluations/full-all/<ALL_RUN>` |

`ALL_MAX_BATCHES=1` stages the first batch. This limit counts from the
start of the plan. Set it to 0 to finish all batches, reusing completed
ones. Only a completed scan publishes the training split. Cache generation
uses the same pinned teacher archive and Transformers 5.19.0.
`ALL_CACHE_RECORDINGS=1` processes the next recording in both directions.
Use 0 to process all remaining recordings.

To start teacher inference during the scan, choose `tpu-all-prelabel`.
`ALL_THROUGH_BATCH` sets an inclusive upper bound from 1 to 190. Set it
to 190 to process every batch committed by the time the job reaches it.
The job stops at the first missing batch without waiting for intake.
When intake starts moving files, the worker stops. Rerun during raw
verification to label files already in `raw/train` at launch. It uses the
same batch receipts and stops once the raw manifest appears. Targets
stay provisional until the full cache checks final training membership.
Finish the prelabel job and the source scan before running `tpu-all-cache`.
Set `ALL_PRELABELS=True` there to reuse matching targets. The default
`False` runs the original cache path.

Run `tpu-all-pilot` once with `ALL_ROWS=4` and again with 8 to compare
device memory and warmed update times. This stage needs only the original
20h caches and d1 snapshot. Both training stages use one TPU and default
to 1 epoch, 1024 MiB blocks and a checkpoint every 1000 updates. The
controls are `ALL_EPOCHS`, `ALL_BLOCK_MIB` and `ALL_CHECKPOINT_EVERY`.

Choose a run name in `ALL_RUN` and keep the same schedule across resumes.
In `tpu-all-train`, `ALL_ACTION=probe` traces up to 2 additional updates
and saves progress. Set it to `train` to resume and select by validation
macro F1. After `selected.json` exists, use `test` for held-out evaluation.

For the optional external comparison, keep the same `ALL_RUN` and select
`tpu-all-eval` after testing. Keep the original B traces and both frozen
external cohorts available. This stage uses the selected checkpoint and
writes test, independent and challenge traces, metrics and a receipt
under the evaluation directory for that run. For optional CPU checks,
use `full-all-<ALL_RUN>` as the variant in [cue timing](cue_timing.md)
and as the second model in a [paired comparison](paired_external.md)
with E.

## Resume the complete comparison

Select `replay` to score the 2 existing A and B traces with no model load.
It reads `teacher-labels` and records both teacher references under
`evaluations/replay`. The final cell displays the raw and decoded agreement
scores and their action counts. The complete experiment saves both
references for all 10 models under `evaluations/comparison/held-out.json`.
The saved reports include [one-step timing differences](evaluation.md)
and premature responses grouped by the teacher's state.

After the rank-32 test and independent sample are present, select
`tpu-research` on a single TPU. This stage resumes C, D and E, fixes the
winner by validation macro F1, and runs the [precision study](precision.md).
The INT4 correction starts with a 2-update probe. Validation and test
metrics are separate. The stage also prepares test-only features from the
3 independent sources. It then runs the [test comparison](comparison.md)
on A through E and all 5 precision variants.

Each model process exits before the next one loads. The GitHub checkout
and logs preserve the source version and invoked arguments. Rerun the
same revision and stage to continue interrupted work. Keep the original
Drive root intact across sessions. Only the data stages can read the
Hugging Face secret. The TPU stages operate on local or mounted files.

### Host memory cutoff

Colab defaults to a 35 GiB host memory limit for children launched by
`tpu-extend`, `tpu-research`, `tpu-challenge`, `tpu-expand`, `tpu-tuning`,
`tpu-finalist` and all `tpu-all-*` stages. Set `os.environ["TURN_MAX_RSS_GIB"]` before launching
a stage to override it. The finalist and `tpu-all-*` stages
accept limits up to 35 GiB.
The notebook sets the default only in the launcher
environment. Command-line runs outside the notebook opt in by setting
the same variable on Linux.

Once per second the launcher reads each direct child's `VmRSS` from
`/proc`. Above the configured limit it
stops that child, waits up to 5 seconds, then kills it if still running.
The stage reports the PID and measured RSS and exits with an error.
Rerun from the last saved checkpoint after addressing memory pressure.

Linux can drop `VmRSS` while a child exits. The launcher waits up to
5 seconds for its exit status, then retries the reading once. A second
missing reading stops the child and reports the monitoring error.

This sampled cutoff tracks one process's resident host memory. Other
processes and device memory are outside its scope.

### Independent annotation checks

Use `data-inventory` after sampling to compare annotation frequencies
in the sample with the remaining turn corpus. This Colab data stage
reads annotation tracks only. Counts precede the playback and onset tests.

Run `data-realign` after `data-sample` and before the first external
feature pass. This reads the pinned annotation tracks again and records
the earliest unambiguous playback match within the first 2 intervals.
The comparison uses these labels. Repeating the step checks its saved
inventory. The original recordings remain unchanged.

The research stage finishes with a [comparison report](report.md)
under `evaluations/comparison/`. Its final cell reads the saved tables.

## Separate interruption evaluation

Run `data-challenge` on the Colab data VM after the annotation inventory.
This selects 12 conversations per stratum before scoring. It checks for
previous conversations and speaker pairs. The notebook displays only
aggregate counts. Both playback directions stay in `datasets/challenge`.

After the main report exists, run `tpu-challenge` on the TPU. This
separate [comparison](challenge.md) scores the same 10 frozen models
using the same teacher and 320 ms onset rules. It writes
`evaluations/challenge/report.md` and `summary.json`. Interpret the
class recalls within the sampled conversations. Keep the two reports
separate because the challenge deliberately samples frequent interruptions.

## Optional validation trials

After `tpu-research` and `tpu-challenge`, choose `tpu-tuning` to compare
new adapters with rank 32 on the original validation timeline. The
notebook passes the checkout revision to the launcher. Use the same
revision when resuming a trial.

Set `TUNING_TRIALS` to distinct names separated by commas. The default
`attention64,conv64` compares projection placement. Choose `all128` or
`all256` for higher ranks, `lr32` for a lower learning rate or `rare32`
for more exposure to rare states. Set `TUNING_PROBE_ONLY` to run just
2 updates for each new trial. Clear it to resume. The 2 higher ranks
probe automatically before training.

The `expanded32` and `expanded-rare32` trials need 2 extra stages.

1. Select `data-expansion` on CPU. The notebook passes the same Colab
   secret on standard input to sample [24 more conversations](expansion.md)
   with seed 61. Both perspectives go into the training split.
2. Select `tpu-expand` on TPU to [label and cache](expand_cache.md)
   the sample under `datasets/expansion` on Drive. This builds the
   combined caches in `/content/expanded`. Rerun this stage after a
   runtime reset to restore scratch before tuning.

The notebook passes the combined cache only when a selected trial uses
the extra data. Each trial writes to `checkpoints/tuning/<name>` and
saves its paired comparison in `evaluations/tuning/<name>.json`.

### Compare the finalist

Select `tpu-finalist` after every trial in `TUNING_TRIALS` has finished.
Enter the complete list in tie-break order before the first run. For all
8 trials use the following value.

```text
attention64,conv64,all128,all256,lr32,rare32,expanded32,expanded-rare32
```

The [finalist launcher](finalist.md) verifies each completed trial and
freezes the highest validation macro F1 among them before held-out scoring.
It records the ordered list, ranking and checkout revision in
`evaluations/tuning/finalist/selection.json`. Keep the same revision and
order on resume. Any expanded trial requires the combined cache.

The notebook requests native, BF16, INT4 and INT4 QAT results. The
`TUNING_PROBE_ONLY` switch applies only to `tpu-tuning`. Each variant
writes `evaluations/tuning/finalist/<variant>/metrics.json`.

## CPU diagnostics

When continuing an existing enrollment, keep its original source `REVISION` for
validation, tuning and finalist stages. Switch to the notebook's updated
pin for `diagnostics` and restore the original revision before resuming.

Use the pinned training environment and `JAX_PLATFORMS=cpu`.
[Playback cue timing](cue_timing.md) compares first calls through +3
intervals with the exact frame results and a within-stream chance baseline.
[Paired external comparisons](paired_external.md) compare students on
matching held-out timelines.

Run the notebook's CPU-only `diagnostics` stage after the comparison and
challenge finish. It runs cue timing for all 10 variants on both cohorts,
then compares B to E, INT4 to QAT INT4 and BF16 to INT8 on the independent
recordings. Once all 4 finalist receipts exist, a separate invocation scores
their cues and compares E to the native finalist. Rerun the stage after
the last receipt arrives. Reports go to `evaluations/cue-timing` and
`evaluations/paired-external` on Drive.

## Standalone GPU stages

The standalone commands `train`, `series`, `research`, `precision`,
`compare_runs` and `challenge` accept `--platform gpu`. Use one visible
NVIDIA GPU with the pinned JAX release and its matching CUDA backend.
Set `JAX_PLATFORMS=cuda,cpu` in the launching environment. Checkpoint
restore uses the CPU backend. Model processes require one JAX
GPU and reject a CPU fallback.

```sh
export JAX_PLATFORMS=cuda,cpu
python -m examples.turn_detection.train --platform gpu --smoke --output "$ROOT/smoke-gpu"
python -m examples.turn_detection.series --platform gpu --root "$ROOT"
```

`series` passes the selected platform to both D and E, including their
two-update probes. `research` propagates it to C through E, precision
exports, QAT, and evaluation. Start with the existing caches, including
the teacher targets for each evaluation cohort. Teacher generation still
requires the pinned TPU runtime. The Colab stages and defaults are unchanged.

## Rough audio experiment B

Start from the BF16 weights at step 22,671 of the full-corpus run.
Keep the network, 8 turn states, clean supervision and held-out splits fixed.
Use both sides of a training conversation to simulate playback leaking into
the microphone. Mix clean and treated recordings. Compare the result with
the original checkpoint on the same clean and noisy examples.

Run from a fresh checkout of the exact GitHub commit. Record the source
revision, training order and settings with the new checkpoints. Keep all
audio, labels, model files and run outputs outside the checkout.

Use a private local directory with `teacher-labels/train` and `raw/train`.
For a growing GCS copy, run `bash examples/turn_detection/rough_cache.sh
gs://BUCKET/inputs/datasets/all DATA`. The producer publishes the raw
manifest last. Use a fresh destination or resume the same immutable copy.
The cache skips existing files. The transfer samples 1 file in 100 for
readback. Keep the label manifest beside its training directory.

On one TPU use the notebook's full dependencies, Transformers 5.19.0 and
the Google Cloud CLI. Run from the pinned checkout with a fresh GCS prefix.

```sh
python -u -m examples.turn_detection.rough_train --data DATA \
  --checkpoint STEP_DIRECTORY --model TOKENIZER_DIRECTORY \
  --output OUTPUT --destination gs://BUCKET/runs/NEW_RUN
```

Each conversation contributes 1 clean perspective and 1 with delayed
playback, reflections and microphone filtering. Seed 43 fixes the choice.
Use all label counts to set class weights. Shuffle ready pairs first, then
take incoming pairs in filename order. Shuffle windows within 16 streams.
Save that order in run.json. The 8-row batches score 32 new intervals
per row after up to 8 intervals of context.

Reset Adafactor moments. Use 3% warmup and a cosine schedule with a 2e-6
peak for 1 epoch. Save locally and upload after 100 updates, every 2,000
updates and at the end. Resume from the same output directory and commit.

For inference, `rough_step.weights` reads only the packed BF16 parameters.
The trainer and evaluator use the same shape inventory. Keep run.json
with the output to reproduce the exact block order across resumes.

### Competing conversations

Add `--background` to `rough_train` after the training audio cache finishes.
Use a fresh output directory and storage prefix. The default keeps the
original room experiment. The new option selects one microphone per pair
independently of the room treatment. Each training conversation supplies
both background voices for one different training conversation. Seed 43
fixes the assignments in `run.json`. The mixer runs in memory before the
room simulation and mel extraction.

Align the shorter conversation to a random 320 ms boundary in the longer
one. Fade the edges over 10 ms. Set the background 6 to 24 dB below the
foreground using the 90th percentile of 20 ms RMS levels. Skip the mix if
either level is below 0.0025. Keep a fixed gain through foreground pauses.

Keep foreground playback flags and all active turn targets. Where the
foreground target is silence and the scaled background passes the existing
voice activity check, swap the silence and third-party logits. This keeps
the original target confidence. Compute class weights from the original
labels as in B. Compare false stops on background speech alongside genuine
interruptions on the same public and room replays. Score conversations
directed at someone else separately.

### Human onset annotations for training

Run `python -m examples.turn_detection.training_cues --data DATASETS
--output PRIVATE/cues.json --limit 96` in the Colab data runtime. Pass the
approved read credential through the same input pipe as the inventory stage.
Use the frozen raw and annotation manifests in DATASETS. Select recordings
by descending interruption count after intersecting with the actual retained
training split. Keep both microphone perspectives together.

The private file contains hashed training IDs, source checksums and timing
for both annotation tracks. It keeps the 4 supported cue types. Other cues
retain only their times so they can exclude ambiguous events. The original
annotation files stay in temporary Colab storage. Each save includes whole
pairs. Resume the same path to finish or expand a subset before training.
Pin the final file digest before sending it to the trainer.

For experiment D, supply `--training-cues PRIVATE/cues.json --background`
to `rough_train` with the final C snapshot. The trainer checks the raw
manifest, channel mapping and playback counts. It applies the existing
[human onset rules](extra_corpora.md) on the clean timeline before mixing.
Labels stay outside the model input. The original training files stay intact.

Use all annotated pairs and one other training pair per annotated pair,
drawn without replacement with seed 43. Use both microphones. Compute
class weights from the original training inventory. A decision with a
human label contributes 6 weights of hard-label cross entropy alongside
1 weight of teacher KL. Other decisions retain teacher supervision alone.
Each 32-step window with a fresh interruption gets 6 exposures in its
shuffled block. Context never triggers another exposure. All remaining
windows appear once. The run identity includes the timing digest and weights.

Compare C and D on matched public and room replays. Check early and total
interruption counts, median and tail delay, false stops on acknowledgements,
background speech, clean controls and conversations directed elsewhere.
Compare endpoint errors separately. This single continuation tests the
combined training recipe. Extra updates and sampling also change the result.

## Public Full-Duplex-Bench replay

Use `python -m examples.turn_detection.duplex_data --download PATH` on the
remote evaluation host. Use a new directory. Install gdown 5.2.2,
SoundFile 0.13.1 and SciPy there. Use the [upstream v1.0 and v1.5
archives](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/35c6a95dfb0070341b148498d590b589e0f0ce55/v1_v1.5).
The loader selects 7 public archives and checks their SHA-256 digests.
It reads 890 event clips and 498 paired clean controls. Gated CANDOR
clips are outside this run.

Score detector decisions at 320 ms intervals, including 15 ms lookahead.
For overlap tasks, mark playback from the first boundary at least 640 ms
after context. Count a take-turn signal after event onset through 320 ms
after the end. Score the clean counterpart in the same interval. Report
confirmed turns during pauses and before the last second of ICC clips.
This measures the detector alone. The full speaking agent has other delays.

### Export and compare

After training, run this command on the TPU from the evaluation commit.
Use a fresh output directory and GCS prefix.

```sh
python -u -m examples.turn_detection.duplex_eval \
  --baseline ORIGINAL_STEP --checkpoint FINAL_STEP --model TOKENIZER_DIRECTORY \
  --benchmark PATH --output EXPORT_DIRECTORY --destination gs://BUCKET/EXPORT
```

The two [native inference archives](precision.md) contain BF16 and
grouped INT8 weights. Keep detector.json with them for the codebook,
timing and configuration. Each results file contains task scores, counts
and top states in replay order. Compare original BF16 (A), continued
BF16 (B) and reloaded B INT8 using the same 69,788 decision times.
INT8 replay decodes the archive to BF16 for computation.

The separate room test reuses the v1.5 clips. A different public prompt
loops during simulated playback. Each event and its clean control receive
the same donor and room treatment. Report this stress test separately from
the original benchmark.

If Drive limits a download, add `--available` to both commands. The
downloader retains complete archives across attempts and skips unavailable
tasks. Each included task must have its full clip count. Report the actual
coverage. Use a new results prefix if the set of available tasks changes.

For a complete replay when Drive limits downloads, stage the 7 public ZIPs
on the evaluation host. The [pinned mirror](https://huggingface.co/datasets/zhaochenyang20/full-duplex-bench/tree/800e9b2d5493880fdd9e3396e9586344ed707ea8)
uses the original file paths. The importer checks each archive against the
original SHA-256 and verifies clip counts before publishing the directory.
Keep the input ZIPs in a separate directory from the extracted clips.

```sh
hf download zhaochenyang20/full-duplex-bench --repo-type dataset \
  --revision 800e9b2d5493880fdd9e3396e9586344ed707ea8 \
  --include '*.zip' --local-dir ARCHIVES
python -m examples.turn_detection.duplex_data --archives ARCHIVES --download PATH
```
