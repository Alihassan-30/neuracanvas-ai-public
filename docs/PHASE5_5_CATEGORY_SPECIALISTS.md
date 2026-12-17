# Phase 5.5: AFHQ category specialists

This feature branch starts at application checkpoint `638c1d2`. The failed
residual, progressive and adaptive experiments remain on their research branch;
their architectures are not integrated here. The existing default remains the
64-pixel DiffAugment epoch-50 model. The three specialists are experimental,
not replacements or a claim of improved image quality.

## Dataset and initialization

The existing AFHQ training split contains 5,153 cats, 4,739 dogs and 4,738
wild animals. Each validation category has 500 images. The original category
IDs are cat=0, dog=1 and wild=2. The specialists retain the original three-way
conditional architecture and embedding indices, but their metadata exposes
only their supported category. Each training run has a text manifest pointing
to the original training images; images and partitions were not copied or
modified. The API rejects unsupported categories rather than renumbering them.

Each specialist restored the complete shared epoch-50 R1 checkpoint, including
raw generator, EMA, discriminator, both Adam optimizer states and TensorFlow
RNG; optimizer counters were retained while the specialist epoch counter was
reset. These are separate category-specific trajectories, not exact
continuations of the original three-class data distribution. Runs have
independent weights, RNG state, manifests, metrics, metadata and complete
per-epoch checkpoints. Each epoch-boundary checkpoint restored successfully;
mid-epoch data-iterator replay is not claimed.

## Training and verification

Native 128 x 128 RGB, latent dimension 128, batch 16, fixed DiffAugment,
R1 gamma 10 every 16 steps, EMA 0.999 and Adam 0.0002/beta 0.5/0.999 were
used. The dog GPU smoke benchmark executed real forward/backward optimizer
steps on synthetic tensors at 267 images/s with a 556 MiB TensorFlow allocator
peak; it excludes image decoding. The three full-data category runs were
executed sequentially. Times below are epoch-loop totals and exclude startup,
checkpoint export and evaluation.

| Category | Images per epoch | Epochs | Presentations | Epoch-loop seconds | Final optimizer updates |
|---|---:|---:|---:|---:|---:|
| Dog | 4,739 | 5 | 23,695 | 110.0 | 47,235 |
| Cat | 5,153 | 5 | 25,765 | 122.6 | 47,365 |
| Wild | 4,738 | 5 | 23,690 | 108.3 | 47,235 |

Losses and gradients were finite. First-epoch allocator peaks were roughly
2.1–2.4 GiB; GPU device totals include other allocations and were not sampled
as complete per-run peaks. TensorFlow emitted layout optimizer warnings. The
fixed-seed raw and EMA grids show varied recognizable subjects, with blurred,
painted textures and malformed eyes/muzzles still present. Raw weights often
show more color and anatomical artifacts than EMA.

## Matched held-out evaluation

The shared epoch-50 EMA and specialist epoch-5 raw/EMA generators were
evaluated on 512 identical normal latent inputs per intended category using
seed 55672 and 500 validation photos, with the same MobileNetV2 protocol as
Phase 3. The category proxy is nearest held-out feature, not an independent
classifier. The nearest-training screen covers only 32 images per category
and cannot rule out memorization. KID is not a photorealism measurement.

| Category | Shared KID | Specialist EMA KID | Shared / specialist proxy agreement | Shared / specialist feature cosine | Specialist max nearest cosine |
|---|---:|---:|---:|---:|---:|
| Dog | .2018 | .2265 | 476 / 477 | .414 / .420 | .800 |
| Cat | .0914 | .0997 | 509 / 508 | .583 / .588 | .850 |
| Wild | .0759 | .0667 | 496 / 494 | .497 / .480 | .877 |

The dog and cat KID scores worsened on this seed set; their 128-image subset
ranges overlap but are descriptive, not confidence intervals. Wildlife KID
was lower. Matched grids show similar subject diversity and persistent visual
defects, without an obvious consistent material visual regression or convincing
quality improvement. Epoch 3 and epoch 5 were compared; epoch 5 is the
provisional experimental choice among these tested milestones, not a proven
global optimum. All other checkpoints are retained. Without a matched continued
shared-model control, these observations do not establish a causal benefit of
specialization. A human should review the complete comparison grids before
using any specialist for a high-stakes demonstration.

Native images, raw/EMA/source 32-sample grids, 512-sample metrics, subset
variation and limited feature-neighbor screens are under
`artifacts/metrics/phase5_5_{dog,cat,wild}/`; epoch-3 comparisons are under
the corresponding `_early` directories. All are local excluded artifacts.

## Integration and deployment scope

The registry exposes only installed, checksum-matching epoch-5 specialists as
experimental. A family selection routes each category to its own model; actual
model ID, category, seed and checksum remain in API results and history. The
two-entry on-demand cache remains in use. The shared models remain selectable.
Windows CPU direct and API decoded PNGs matched exactly for tested seeds;
unsupported categories were rejected. Local first-image timings on this machine
were approximately 80 ms cat, 22 ms dog and 23 ms wild after model load; these
single measurements are not deployment guarantees.

The ML suite, React build, batch/API tests, direct inference comparison and
headless Chrome studio tests passed against a separate local staging service.
The original service on port 8000 was not restarted. Updated code was verified
on port 8001. The MacBook Air M5 and intended ThinkPad have not been tested;
CPU setup and artifact-transfer steps are in `deployment/macbook/README.md`.
Weights and data are excluded from Git and require separate safe transfer.
