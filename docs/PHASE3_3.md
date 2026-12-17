# Phase 3.3: high-resolution evaluation and model registry

Phase 3.2 source and documentation were committed as `5c3f6de`. Large datasets,
model archives, samples, and TensorFlow checkpoints remain local artifacts and
are not part of Git. Retain the complete `highres-r1/state` directory and the
epoch-45 and later EMA archives when moving or backing up the experiment.

## Training and evaluation

The R1 run resumed from its complete epoch-45 checkpoint and completed epochs
50, 55 and 60, preserving complete checkpoint state at each milestone. The epoch-50 fixed
grid is `artifacts/checkpoints/highres-r1/samples/epoch-050.png`; the corresponding
raw-versus-EMA grid is `samples/raw-vs-ema-050.png`. The latter demonstrates
that painted texture and malformed details occur in both sets of weights. EMA
alone is therefore not an established cause. Limited learned spatial detail,
augmentation, model capacity, normalization and upsampling remain hypotheses;
the observations do not isolate any of them. No architecture change is claimed.

The 512-generated/500-validation images per category protocol uses MobileNetV2
features; these KID values are not interchangeable with other extractors or
preprocessing. The repeated-subset percentile intervals in `metrics.json` are
descriptive sampling variation, not formal confidence intervals.

| Model | Cat KID | Dog KID | Wild KID |
| --- | ---: | ---: | ---: |
| DiffAugment 64 epoch 50 | 0.5698 | 0.6957 | 0.4936 |
| R1 128 EMA epoch 45 | 0.1112 | 0.2226 | 0.0894 |
| R1 128 EMA epoch 50 | 0.0940 | 0.1907 | 0.0733 |
| R1 128 EMA epoch 55 | 0.0857 | 0.1740 | 0.0651 |
| R1 128 EMA epoch 60 | 0.0785 | 0.1659 | 0.0647 |

At epoch 50 the R1 mean pairwise feature cosine is 0.573 (cat), 0.407 (dog),
and 0.486 (wild). This is a diversity indicator, not proof against collapse.
At epoch 55 the corresponding cosine values are 0.572, 0.413 and 0.490.
At epoch 60 they are 0.568, 0.401 and 0.493. Epoch 60 is the best
quantitative candidate under this protocol, but is not a visually approved
replacement: its blind grids show mixed changes, remaining facial defects, and
the corresponding raw weights have deteriorated.
The raw-versus-EMA comparison at `samples/raw-vs-ema-055.png` shows stronger
color and eye artifacts in some raw samples; both versions retain defects.
By epoch 60, the fixed raw-weight grid shows stronger color casts and damaged
eye detail than earlier raw grids. EMA is more stable, but the raw-weight
deterioration is a reason to stop at epoch 60 rather than extend the run.
The nearest-validation-feature category proxy agrees with the requested class
for 506/512 cats, 468/512 dogs and 504/512 wild samples. These are proxy
results, not independent human labels; the validation leave-one-out proxy is
98.8–99.4% depending on class.
At epoch 45, agreement was 505/512 cats, 457/512 dogs and 496/512 wild.
At epoch 55, agreement was 504/512 cats, 472/512 dogs and 503/512 wild.
At epoch 60, agreement was 505/512 cats, 467/512 dogs and 500/512 wild.
The epoch-60 EMA archive SHA-256 is
`be6e754e14e3c89b421e157de8562622da99e67840dfd2ae656b0b0a3b8edc0c`.
Nearest-training-feature screening of 32 fixed samples per category gave maximum
cosine similarities of 0.864 (cat), 0.825 (dog), and 0.846 (wild) for the
epoch-50 EMA model. The pairs and scores are in `evaluation-050-expanded`;
visual inspection of the cat pairs shows resemblance but no obvious identical
copy. This small feature-space screen cannot rule out memorization.
All four evaluated candidates have separate `neighbors.json` and nearest-pair
grids in their respective evaluation directories.
Fixed-seed comparisons with 32 native-size examples per category are in
`evaluation-050-expanded/comparison-{cat,dog,wild}.png`. Blinded epoch-45 and
epoch-50 comparisons and a separate answer key are in `blinded-045-050`.
The four-checkpoint blinded comparisons are in `blinded-045-060`.
Some epoch-50 dog portraits look more defined, but blurred, painted and
anatomically inconsistent faces remain. KID alone does not justify promotion.

Epochs 48–50 took 52.6–54.7 seconds each on the RTX 3070 Ti, about 268–278
images/s; TensorFlow reported 619–677 MiB peak allocation, while total observed
GPU usage was approximately 5.6 GiB. Epochs 46–47 ran slower during competing
CPU/process activity. Metrics, gradient norms and timings are recorded in
`artifacts/checkpoints/highres-r1/metrics.csv`.

## Registry and API

`backend/app/model_registry.json` registers the verified 64-pixel default and
the experimental native 128-pixel epoch-45 EMA model. Archive metadata supplies
the architecture, categories, latent dimensions, normalization and resolution;
the registry supplies the checksum, name, dataset and release status. A bounded
two-entry, on-demand cache hashes and loads the same archive snapshot. Listing a
loaded model reports its in-memory identity even if the disk file changes.
Changing an archive requires a matching registry checksum and service restart.

`GET /api/models` lists installed registered models, `GET /api/models/{id}`
returns loaded metadata, and `POST /api/generate` accepts the existing
`class_name` and `seed` fields plus an optional `model_id`. Omission selects
the existing 64-pixel default. PNG responses include model SHA, ID, category and
seed headers. The studio retrieves categories and native dimensions from model
metadata and provides native and enlarged previews and native PNG download.
An older single-model backend can still serve the default studio through the
frontend's `/api/model` fallback.

## Verification and limits

Eleven ML tests passed, including registry checksum and loaded identity regression
tests. The React production build passed. Headless Chrome exercised all 15
category/seed combinations on the default model and all three categories on
128-pixel mode, checking decoded pixels against API output, captions, switching,
and overlap protection. This passed against both a staging API and the running
native Windows server on port 8000. Separate WSL CPU direct-vs-API tests for
both models, all categories and seeds 2 and 49 showed exact decoded pixel
agreement, native PNG dimensions and deterministic repeats; invalid IDs and
categories were rejected.
The Windows server was kept running during development and must be restarted
to pick up the final backend cache and metadata-validation changes. The final
source was exercised on the separate WSL staging server.

In a warm local WSL CPU run, independent archive loading took 0.214 s (64) and
0.160 s (128), and mean API latency over six requests was 0.027 s and 0.031 s,
respectively. These are machine-specific measurements under concurrent activity,
not deployment guarantees. The verifier's process peak RSS after both models was
about 617 MiB; it is not a measurement of the complete server process.
The WSL staging server's resident set was approximately 650 MiB with both
models exercised; this is one process snapshot, not a system-wide peak.

The experimental model is not promoted: visual approval is still required.
Native macOS execution has not been
verified. Artifacts and evaluation images may be missing on another checkout.
