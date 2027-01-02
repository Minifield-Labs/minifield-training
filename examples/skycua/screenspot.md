# ScreenSpot-v2 comparison

Use the [OS-Copilot release](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c)
for evaluation only. It has 334 desktop, 501 mobile and 437 web requests.
The [SkyCUA evaluator](https://github.com/Accio-org/SkyCUA/blob/41490cd327296e3fdfae4b166487cea679f2cfa6/tools/evaluate.py)
uses the top-left corner, width and height unless the row specifies
two opposite corners. Divide x by native width and y by native height.
Include points on the boundary. Some labels extend past the bottom or
right edge. Intersect them with the visible frame and retain those rows
in the total. This preserves the inclusive test for on-screen predictions.
The `clipped` subset tracks these labels. Refusals on visible targets miss.

## Prepare the files

Set `ROOT` to the training directory. Keep the image archive intact.

```sh
revision=5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c
url="https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/$revision"
mkdir -p "$ROOT/screenspot"
for name in screenspot_{desktop,mobile,web}_v2.json screenspotv2_image.zip; do
  curl -fsSL "$url/$name" -o "$ROOT/screenspot/$name" || break
done
```

The reader checks all 4 SHA-256 digests before evaluation. It builds the
same Find prompt as the SkyCUA loader. The center of the labeled box
supplies the record's reference point. Only the prompt and screenshot
enter the predictor.

## Check training overlap

Run this once on CPU. It uses the original admission rules across all
4 stages. It never updates the model or changes the benchmark.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -u -m examples.skycua.overlap \
  --root "$ROOT" --output "$ROOT/overlap.json"
```

Count identical encoded files and identical RGB frames at the initial
768 by 512 resolution (transposed for portrait). Compute the minimum
color distance to any training frame after reducing both to 16 by 16 RGB
thumbnails. Report root mean square distance in units of 1 out of 255.
A distance of 5 or below flags a similar layout for a sensitivity check.
Different screens can share a layout. Report exact matches separately.

## Measure the released D1 box interface

Both interfaces use `screenspot.evaluate` to batch tasks, group them by
platform and target type, measure miss distances and count hits per
screen. Both input dimensions must be positive multiples of 32.
Supply the longer edge first. The loader swaps the dimensions for portrait frames.

Use the [offline CPU setup](baseline.md#setup). After scoring a policy at
the desired size, run the original D1 box API on the same resized RGB
frames. Pass the unmodified task instruction with `--no-header`.
Use the reference's presence threshold of 0.5 and score the center of
each returned box. Abstentions count as misses.

```sh
JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 python -u -m examples.skycua.baseline \
  --root "$ROOT" --screenspot 768 512 --no-header \
  --versus "$ROOT/parent.json" --output "$ROOT/d1-384.json"
```

The paired difference here is original D1 minus the specified policy.
The comparison requires the same benchmark, overlap report and input
size. Reuse the command with `1152 768`, a matching comparison and
a fresh output path for larger frames.

## Score a checkpoint

Run this after the overlap report is complete. Use a fresh output name
for each pair of weights and image dimensions.

```sh
python -u -m examples.skycua.external --root "$ROOT" \
  --snapshot "$PARENT" --output "$ROOT/parent.json"
python -u -m examples.skycua.external --root "$ROOT" \
  --snapshot "$CANDIDATE" --output "$ROOT/candidate.json" \
  --versus "$ROOT/parent.json"
```

The default uses each checkpoint's training resolution. Supply
`--size 1152 768` to vary inference resolution alone. Portrait inputs
transpose the two lengths. Each prediction uses one visible screenshot
and one instruction. The scorer requires a click inside the labeled box.

Each pair in `scores` contains hits and requests. `all` includes every
request. `no_exact` excludes exact file and initial pixel matches.
`distinct` also removes near matches under the thumbnail test. The
remaining groups report platform, text or icon and the combinations
of those categories. With `--versus`, the evaluator pairs the full set
by screenshot and reports a 95% interval from 10,000 cluster resamples.
Use `--gcs` to store and verify each report with the private checkpoints.

Compare miss distances separately for text and icons in `outcomes`.
A click inside the box or on its boundary counts as a hit. For a miss,
measure the shortest Euclidean distance to the box after dividing each
axis by the corresponding screen dimension. The `edge` group ends at
0.03, `near` ends at 0.1, and `far` covers larger errors. These distances
stay fixed across resolutions. Other operations count as misses in
`other`, regardless of the predicted location.
