# Phase 6.1: Flowers recovery by domain adaptation

## Scope and provenance

This is an isolated adaptation of our own AFHQ R1 epoch-50 model, not training
from random initialization. No externally pretrained generator or new dataset
was downloaded. The source training state is `highres-r1/state/ckpt-50`;
its index SHA-256 is `7e40b27a808f66098834c379a54dc43a2fc258d9a4f056da6b568f582469c539`
and data SHA-256 is `33449af09c6aa5db94b81fe58552d2f7556a4a1be5045ca9d929d03ce7fc4a2d`.
Weights were restored from the raw source generator and discriminator rather
than from the EMA export. Source and target use the same native 128-pixel
architecture. The source generator has three animal labels; the target has
five flower labels. The new experiment and its complete states are under
`artifacts/checkpoints/phase6-1-transfer/` and do not replace previous models.

[Transferring GANs](https://arxiv.org/abs/1805.01677) investigates GAN
adaptation, including conditional GANs; [Zhao et al.](https://proceedings.mlr.press/v119/zhao20a.html)
examine transferring GAN filters between perceptually different domains.
Neither establishes that this particular adaptation will work. The existing
Flowers archive's individual author list and CC BY 2.0 terms remain in the
original dataset `LICENSE.txt`; attribution obligations apply to reused
photos. No independent conclusion is made about institutional academic policy
or downstream rights. The AFHQ source is the project's own previously trained
artifact; verify dataset and institutional permissions for the intended release.

## Diagnostics and transfer

Both AFHQ and Flowers use the same Keras high-resolution generator and
projection discriminator; the conditioning vocabulary is different. The
real-image pipeline decodes RGB and uses antialiased bilinear 128x128 resize,
then scales with `image / 127.5 - 1`; the generator emits tanh in [-1,1].
The discriminator minimizes `softplus(-real) + softplus(fake)`, the generator
minimizes `softplus(-fake)`. Fixed differentiable color, translation and cutout
apply to both paths; R1 gamma 10 is applied every 16 discriminator steps with
the lazy regularization multiplier. Generator and discriminator run in
training mode in steps, with generator batch-normalization running statistics;
sample exports run in inference mode. EMA starts equal to the generator and is
updated at 0.999. The same schedule and training preprocessing were retained.

The old epoch-20 checkpoint diagnostic used one real training image per class
and is not a statistically meaningful separability benchmark. Its real logits
were [0.459, -0.433, 0.153, 2.092, 0.117] and corresponding fake logits were
[0.084, 0.111, 0.157, -0.493, -0.362]; they overlap. On this small diagnostic,
the raw and EMA mean absolute pixel differences for a fixed latent and different
labels were 0.331 and 0.207; for varying latents with one label they were 0.603
and 0.376. Differences alone do not establish recognizable categories or
adequate diversity. A fresh in-memory diagnostic Adam step had generator
gradient norm 10.994 and changed 19 trainable tensors. The normal training
logs and augmentation gradient tests also show updates; no unsupported root
cause is inferred. Training-label counts were 513, 505, 718, 559 and 639 in
the original mapping order: roses, daisy, dandelion, sunflowers, tulips.

The transfer mapping copies all six generator convolutions including the RGB
head, all five generator batch-normalization layers including running values,
the five discriminator convolutions, and only the 128 noise rows of the
generator's 192-by-4096 input projection. The RGB head and BN values supply an
initial image prior and can retain animal bias; all remain trainable. The 64
conditioning rows, both five-class embeddings, discriminator feature and score
heads, and both optimizers are fresh. Every copied shape and value is checked,
and the untouched conditioning rows are checked exactly. `transfer.json`
records all mapped shapes and checkpoint hashes. EMA is initialized only after
the transfer. Smoke testing on the RTX 3070 Ti verified finite loss and gradient,
actual parameter changes and checkpoint restore (8 measured steps, ~342
synthetic images/s, ~521 MiB TensorFlow allocator peak; excludes other GPU use).
The conservative 0.0001 learning rate is half the prior 0.0002 and was a
heuristic choice, not a measured or proven optimum; the smoke result verifies
numerical operation, not suitability for generalization.

## Evaluation protocol

Checkpoint selection uses the original tuning split, 128 generated images per
category with seed 6061 and the same MobileNetV2 KID pipeline as the original
epoch-5 baseline. Grids show at least 32 native images per category. Feature
cosine diversity and a 32-image nearest-training screen are limited diagnostics,
not proofs of coverage or absence of memorization. The nearest-feature category
proxy is unreliable on out-of-domain abstract outputs and must not be treated as
a validated classifier. The original held-out set has already been used in
Phase 6; it is not an untouched benchmark. See `PHASE6_MULTI_DOMAIN.md` for
original partitions, licensing details and prior baseline results.

## Results and release decision

Twenty complete epochs ran, with 58,680 image presentations and 3,680
optimizer updates. Complete states and EMA `.keras` exports were retained at
epochs 5, 10, 15 and 20. Epoch loops totaled 258.5 seconds excluding startup,
exports and evaluation; peak TensorFlow allocator use was 2,345.9 MiB, excluding
other GPU allocations. Losses and gradients remained finite. At epoch 20 the
mean generator/discriminator losses were 0.997/1.169 and mean gradient norms
4.410/11.498. TensorFlow emitted layout-optimizer warnings; training completed.
Raw and EMA grids for all five categories were inspected at epochs 5, 10, 15
and 20. Outputs varied with latent but retained animal-like and distorted
structures. By epoch 20 labels often changed color more than object structure;
petals and centers were not reliably recognizable. There was no justified
quality basis for epoch 30. No other architecture experiment was started.

| EMA checkpoint | Roses KID | Daisy | Dandelion | Sunflowers | Tulips | Mean KID |
|---|---:|---:|---:|---:|---:|---:|
| Prior failed Flowers epoch 5 | 3.393 | 3.386 | 3.076 | 3.500 | 3.385 | 3.348 |
| Transfer epoch 5 | 1.595 | 1.943 | 1.558 | 1.771 | 1.866 | 1.747 |
| Transfer epoch 10 | 1.481 | 1.827 | 1.399 | 1.782 | 1.780 | 1.654 |
| Transfer epoch 20 | 1.071 | 1.717 | 1.236 | 1.618 | 1.454 | 1.419 |

These use the same tuning photos, 128 generated samples per label and seed
6061. The epoch-20 generated feature mean-pairwise cosines were 0.455, 0.455,
0.470, 0.504 and 0.480 in class order (prior baseline 0.838–0.842). The
maximum nearest-training feature cosines among 32 generated samples were
0.601, 0.628, 0.655, 0.643 and 0.651. The out-of-distribution nearest-feature
proxy reported 55, 19, 82, 71 and 19 matches out of 128, but its tuning
leave-one-out performance and prior failure make those numbers unsuitable as
proof of category identity. A separately validated flower classifier was not
built in this bounded experiment. Epoch 20 was the lowest-KID research
checkpoint, **not a viable model selection**; independent latent seed 6063
against the same tuning set gave mean KID 1.325 and still failed visual review.
No independent held-out claim is made.

The epoch-20 EMA SHA-256 is
`3489a5db1ac102c68119c54940857d6a19f47a2848abefb2d96f5828c79a0e8c`.
On native Windows CPU, `keras.models.load_model(..., compile=False)` produced
an exactly repeatable `(5, 128, 128, 3)` float batch using inputs `(5, 128)`
and five labels `(5, 1)`; observed range was approximately [-0.9997, 0.9998].
The 32-per-class [tuning grid](../artifacts/metrics/phase6-1-tuning-020/grid.png)
and [independent-seed grid](../artifacts/metrics/phase6-1-tuning-020-seed6063/grid.png)
contain genuine native-size generated images; original individual PNGs and
metrics are alongside them. Checkpoints and sample grids are local artifacts
and are not committed to Git.

**Do not register Flowers for the semester studio.** The model is not
recognizable enough and the frontend lists only verified registered models.
The existing animal models, manifest splits, ports 8000/8001, and normal
registry are preserved. The prior source checkpoint hashes were rechecked and
match those above. The isolated test fixture can expose an unpromoted research
archive solely to test domain switching; its passing result is not a quality
endorsement. A further research decision is needed before Flowers can be
enabled; no claim is made about deployment on untested machines.

Verification: 17 ML tests passed, including transfer mapping and existing API
fixture tests; the React production build passed. The isolated browser fixture
passed five-class direct/API PNG comparison, domain switching and offline
assets; the existing animal batch/single reproduction, PNG, ZIP, seed and
concurrency regression passed. One attempt to run the browser fixture in the
project venv lacked `websocket-client`; it passed using the already installed
system Python. The transfer smoke test saved and reloaded a full state.
