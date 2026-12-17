# Phase 6: Flowers and multi-domain generation

Status: **Flowers model not viable; integration infrastructure is tested but
the Flowers model is not registered.** Animals and their specialists remain
available. This branch starts from specialist commit `b610546`.

## Dataset and partitions

The original Lab 09 photographs were found in the existing lab directory;
the lab files were read without modification. Its `flower_photos.tgz` has
SHA-256 `4c54ace7911aaffe13a365c34f650e71dd5bf1be0a58b464e5a7183e3e595d9c`,
matching the known official archive. The original `LICENSE.txt` remains with
the photos and lists individual photographers. It states CC BY 2.0 and asks
for attribution; academic use does not remove attribution obligations. See
the [TensorFlow dataset documentation](https://www.tensorflow.org/tutorials/load_data/images)
and the [CC BY 2.0 terms](https://creativecommons.org/licenses/by/2.0/).

All 3,670 files decoded as RGB. Original dimensions span widths 143–1024 and
heights 159–442, with 345 distinct sizes. Counts and deterministic mapping:

| Class | ID | Total | Train | Tuning | Held-out |
|---|---:|---:|---:|---:|---:|
| roses | 0 | 641 | 513 | 64 | 64 |
| daisy | 1 | 633 | 505 | 64 | 64 |
| dandelion | 2 | 898 | 718 | 90 | 90 |
| sunflowers | 3 | 699 | 559 | 70 | 70 |
| tulips | 4 | 799 | 639 | 80 | 80 |

Seed 6060 created 2,934/368/368 train/tuning/held-out manifests. Three exact
duplicate groups were found, including a photo with both rose and tulip labels.
Every exact-byte duplicate group stays in one partition; conflicting labels
were retained and recorded. This does not rule out perceptual near-duplicates.
The original files were not silently removed. The manifest and representative
grids are local excluded data under `data/processed/flowers/`. A small sample
of 128-pixel previews retained recognizable flower structure, with some wide
scenes and varied framing. The preview uses Lanczos; training uses RGB
antialiased bilinear resize directly from originals, so these are not claimed
to be pixel-identical transforms.

## Architecture and training

An independently initialized five-class conditional GAN uses the existing
128-pixel Keras architecture, latent dimension 128, projection discriminator,
fixed DiffAugment, R1 gamma 10 every 16 steps, Adam 0.0002 (beta 0.5/0.999),
and EMA decay 0.999. No AFHQ or pretrained generator weights were used. Smoke
testing exercised all five labels, gradient updates, R1, EMA initialization
and checkpoint restoration: 271.7 synthetic images/s, 558 MiB TensorFlow
allocator peak, 1,858,979 generator and 1,870,881 discriminator parameters.
Real-data epoch loops typically reached about 215–240 images/s after startup;
first-epoch TensorFlow peak was 2,344 MiB. These figures exclude other GPU
allocations and are not guaranteed throughput.

Epochs 1–22 completed, totaling 64,548 image presentations and about 317.2
seconds of epoch-loop time. Complete checkpoints and EMA exports were saved at
epochs 5, 10, 15 and 20. The process was stopped during the next epoch after
inspection showed persistent repeated abstract contours and worsening saturated
artifacts across milestones. The incomplete epoch was not checkpointed; epoch
21/22 metrics and grids are retained, but their full training states are not.
Losses and gradients were finite and TensorFlow emitted layout-optimizer
warnings. The model did not produce reliably recognizable flowers and was not
extended to epochs 25–50 or promoted.

## Evaluation and decision

Tuning comparisons used 128 generated examples per class, seed 6061, and the
actual 64–90 tuning photos per class. Mean MobileNetV2 KID was 3.348, 4.182,
5.380 and 4.918 for EMA epochs 5, 10, 15 and 20 respectively. Epoch 5 was
selected as the least-degraded *research checkpoint* using these scores and
inspection of the grids, not as a viable Flowers model. Independent seed 6062
then generated 512 examples per class for the held-out evaluation:

| Class | Held-out photos | KID | Mean pairwise feature cosine | Proxy agreement / 512 | Maximum nearest-training cosine, 32 samples |
|---|---:|---:|---:|---:|---:|
| roses | 64 | 3.349 | .853 | 0 | .552 |
| daisy | 64 | 3.279 | .853 | 512 | .587 |
| dandelion | 90 | 3.192 | .852 | 0 | .625 |
| sunflowers | 70 | 3.540 | .851 | 0 | .481 |
| tulips | 80 | 3.541 | .852 | 0 | .530 |

Mean held-out KID was 3.380. The nearest-held-out-feature category proxy had
leave-one-out agreement only 53% for roses and 80–89% for the other classes,
and assigned every generated category to daisy. It is not a reliable classifier
for these out-of-distribution abstract samples; the agreement figures do not
prove class identity. Small reference sets introduce uncertainty. The limited
training-neighbor screen cannot rule out memorization. Flowers KID must not be
compared directly with AFHQ KID as a universal quality ranking.

Native PNGs, 32-per-class grids and reports are in
`artifacts/metrics/phase6-flowers-tuning-{005,010,015,020}/` and
`artifacts/metrics/phase6-flowers-heldout-005/`; training samples and complete
states are in `artifacts/checkpoints/phase6-flowers/`. The selected research
archive is `generator-ema-005.keras`, SHA-256
`59748d675139d33b26f20fe79bbd1acaae48528dd67112c2d30f60229840b9a4`.
It must not be represented as a successful or production Flowers generator.

## Application and verification

The backend now provides domain metadata and `/api/domains`; requests can
specify a domain and mismatches are rejected. Model ID, version, checksum,
category, seed, resolution and duration are retained in response metadata.
The frontend has a dynamic domain selector and keeps model-specific category
selection, history and exports. No Flowers archive appears in the normal model
registry because the viability gate failed. The 64-pixel default, shared
128-pixel model, three specialists and two-entry bounded cache are preserved.

An isolated temporary test registry and server exercised all five flower
labels, native PNGs, direct/API agreement, domain switching and offline browser
assets. This fixture deliberately exposed the unpromoted research archive only
inside the test and is not a quality acceptance. On Windows CPU the research
archive loaded in 0.166 s; first class inference timings ranged from 0.019 to
0.069 s in one run, with exact same-seed PNG repeats. These are not deployment
guarantees. The ML suite, React build and animal API/browser regression tests
passed. The previous stable port 8000 and specialist port 8001 were untouched;
new backend code was verified on a separate staging port. Native macOS and the
target ThinkPad have not been tested.

Phase 6 remains incomplete: a viable Flowers generator and its public domain
entry require a separate reviewed decision. Do not silently register this
checkpoint or claim the requested Flowers demonstration has passed.
