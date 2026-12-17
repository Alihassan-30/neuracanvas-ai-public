# Phase 5.4: controlled adaptive augmentation

Research branch based on `018fb10`; no application or model-registry change.

## Discriminator diagnostic

The epoch-50 R1 checkpoint was restored and evaluated on 500 randomly selected
training images and all 500 validation images per class, with the same RGB,
128-pixel antialiased preprocessing and independently replayed fixed-policy
augmentation draws. The mean train/validation logits were 0.223/0.163 cats,
0.083/0.020 dogs and 0.572/0.477 wild when clean; with the same augmentation
conditions they were 0.159/0.108, 0.026/-0.032 and 0.501/0.424. The sampled
training logits are higher, but these are single-checkpoint observational
measurements, not proof of overfitting or its cause. Fake raw/EMA logits,
positive fractions and sigmoid scores are recorded by category in
`artifacts/metrics/phase5_4_discriminator_audit.json`. The previous raw/EMA
grids show degraded eyes and painted textures in both, more pronounced in raw.
Original training metrics and generator/discriminator gradient norms are in
`artifacts/checkpoints/highres-r1/metrics.csv`.

## Intervention and control

An independently written ADA-inspired controller adjusts a per-image
probability for the existing differentiable color, translation and cutout
pipeline. Real and fake augmentations use independent draws with the same
policy. Probability starts at 0.5; every four batches the real-logit sign
average is compared with target 0.6, and p changes by signed images/500,000,
clipped to [0,1]. The controller, partial statistic, random streams and
optimizer/model state are checkpointed. The fixed arm applies the original
policy at probability 1. Both retain the same R1 gamma 10 every 16 updates,
batch 16, EMA 0.999, source models and optimizer states.

Both arms use a separate checkpointed augmentation RNG initialized to 5404,
and the same restored source RNG for latent inputs. This preserves matched
latent streams across arms but differs from the historical trainer, which
shared one RNG for latent and augmentation draws. The experiment is not a
complete StyleGAN2-ADA implementation; see the [ADA paper](https://arxiv.org/abs/2006.06676).
Identity at probability zero, differentiability, seeded reproducibility,
controller bounds/checkpoint restore and the R1 second derivative passed tests.

Synthetic 40-update benchmarks after three warmups measured 205.2 images/s
fixed and 162.7 images/s adaptive, with TF allocator peaks of 676 and 654 MiB;
these exclude real-data decoding and are not end-to-end predictions.

## Completed paired training

Each arm completed ten additional full epochs (51–60), 146,300 image
presentations per arm. Epoch loops totaled 692.1 seconds fixed and 596.1
seconds adaptive, excluding initialization, diagnostics, export and evaluation.
All epoch metrics were finite; checkpoints, raw and EMA archives and fixed
samples were saved each epoch. TensorFlow emitted layout-optimizer warnings
but training continued. Adaptive probability decreased from 0.5 to 0.4401;
its epoch-60 mean real sign was 0.576, real/fake mean logits 0.321/-0.314,
and generator/discriminator mean gradient norms 2.37/6.94. Fixed epoch-60
sign was 0.532, logits 0.289/-0.283 and gradient norms 2.33/6.82. These
averages do not establish causation or image quality. Raw outputs retained
distortions, but the inspected milestone sequence did not show persistent
severe collapse. Metrics and archives are in `artifacts/checkpoints/phase5-4-fixed/`
and `artifacts/checkpoints/phase5-4-adaptive/`.

The EMA epochs 51–60 were generated using 32 identical latent inputs per
category; smaller fixed training grids were inspected at milestones. The 55/60 selections were
compared against the original 50/60 and the 64-pixel reference. The 128-pixel
images remain varied and recognizable, but have painted texture, poor eye
geometry and inconsistent fur. No consistent visual improvement was clear;
all intermediate checkpoints remain available rather than automatically
selecting the final epoch. Blind grids use a uniform 128-pixel bicubic display;
native dimensions appear only in the separate answer key. Native outputs and
grids are under `artifacts/metrics/phase5_4_milestones/` and
`artifacts/metrics/phase5_4_visual_selection/`. Differences in texture and
quality may still reveal model identity despite equal display dimensions.

## Held-out evaluation

Independent seed 54672 was used for 512 generated samples per category and
500 held-out real images per category using the existing MobileNetV2 feature
protocol. Checkpoints 55 and 60 from each arm were both evaluated because the
visual review did not establish a decisive best milestone; epoch 60 is the
representative for subsequent category and nearest-neighbor screens, not a
declaration of visual superiority. KID is not a photorealism metric:

| Generator | Cat KID | Dog KID | Wild KID | Mean KID | Feature cosine (cat/dog/wild) |
|---|---:|---:|---:|---:|---|
| Original R1 EMA 50 | .1032 | .2026 | .0748 | .1269 | .580/.411/.491 |
| Original R1 EMA 60 | .0826 | .1797 | .0649 | .1091 | .574/.405/.488 |
| Fixed EMA 55 | .0852 | .1834 | .0700 | .1129 | .574/.411/.482 |
| Fixed EMA 60 | .0786 | .1785 | .0688 | .1087 | .579/.407/.485 |
| Adaptive EMA 55 | .0976 | .1820 | .0810 | .1202 | .573/.410/.487 |
| Adaptive EMA 60 | .0876 | .1808 | .0724 | .1136 | .577/.407/.486 |

The 64-pixel historical reference scored approximately .5808/.6774/.4888.
Each evaluation JSON includes 100 repeated-subset descriptive ranges; they
are not formal confidence intervals. The adaptive arm does not show a
consistent visual or quantitative improvement over its fixed control.
KID alone cannot select a model. No candidate is integrated or promoted;
the studio remains on its verified 64-pixel default and the existing 128-pixel
experimental model remains available.

Nearest-validation-feature category agreement out of 512 (cat/dog/wild) was
511/470/496 for original epoch 50, 511/469/499 for original epoch 60,
509/480/501 for fixed epoch 60 and 508/470/493 for adaptive epoch 60. This
is a feature proxy rather than independent classification accuracy. Maximum
nearest-training-feature cosine across 32 screened samples per category was
0.867/0.815/0.861, 0.846/0.757/0.865, 0.852/0.760/0.863 and 0.842/0.763/0.864
respectively. This restricted screen cannot rule out memorization. Detailed
matches, screening grids and repeated-subset data are in
`artifacts/metrics/phase5_4_final_{original50,original60,fixed60,adaptive60}/`.
Raw-versus-EMA blinded grids, with 32 inputs per category at uniform display
size, are in `artifacts/metrics/phase5_4_raw_ema_blinded/`.

The experiment is closed without a successful candidate. Further action needs
human review of the blind grids and a new research decision; no further
architecture experiment was started. Sixteen ML regression tests and the
React production build passed. The paired runs checkpoint RNG/controller
state at epoch boundaries; exact mid-epoch input-iterator replay is not claimed.

## Super-resolution feasibility (not trained)

A small residual network could learn from paired AFHQ photographs: antialiased
128-pixel inputs and corresponding 256-pixel targets generated from the
originals. Pixel shuffle or resize-convolution are plausible output layers;
both need artifact and CPU portability checks. Reconstruction L1 is a useful
starting objective, with held-out PSNR/SSIM against bicubic interpolation;
those metrics would not establish perceptual fidelity. GAN-generated inputs
have distorted anatomy and texture that are absent from paired real training
images, so real-image scores do not establish behavior on generated inputs.
Inspect actual GAN outputs, preserve original PNGs, and label any resulting
image as enhanced rather than native generation. Memory and latency have not
been benchmarked; tensor size, channel count, batch size and optimizer states
must be measured on the RTX 3070 Ti and Windows/macOS CPUs before committing
to a model. No super-resolution model or application integration was created.
