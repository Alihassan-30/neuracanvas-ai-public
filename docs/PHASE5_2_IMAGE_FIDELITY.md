# Phase 5.2: image fidelity research (in progress)

Research branch: `experiment/advanced-image-fidelity`, based on `638c1d2`.
No new architecture has been trained or integrated and no model has been
promoted in this phase.

## Existing baseline

The existing Phase 3.3 evaluation contains 32 matched latent inputs per
category for the 64-pixel DiffAugment baseline and the 128-pixel EMA epoch-50
model, and blinded grids comparing the 128-pixel epochs 45, 50, 55 and 60.
The grids and their answer keys are local excluded artifacts under
`artifacts/checkpoints/highres-r1/`. The epoch-50 cat, dog and wild grids show
recognizable and varied 128-pixel portraits, but also soft or painted texture,
irregular eyes and facial geometry, and occasional category confusion. This
inspection does not establish which of the four 128-pixel checkpoints is best.
Existing quantitative results and their limitations are in `PHASE3_3.md`.

The original AFHQ training and validation directories and all four EMA archives
are present. The prior dataset audit reported 14,630 training and 1,500
validation images, with no byte-identical cross-split images. A new blur,
framing, color and near-duplicate audit has not yet been completed.

## Feasibility and licensing

WSL2 detects the NVIDIA RTX 3070 Ti; Windows reports 8 GiB total GPU memory.
This is hardware detection, not a new architecture benchmark. Previous
128-pixel R1 training throughput and GPU sampling are recorded in
`PHASE3_2.md` and `PHASE3_3.md`; they cannot be used as StyleGAN2-ADA
performance estimates. Neither 128- nor 256-pixel StyleGAN2-ADA training
has been benchmarked here.

StyleGAN2's modulation and regularization are described by Karras et al.,
[Analyzing and Improving the Image Quality of StyleGAN](https://arxiv.org/abs/1912.04958).
The ADA method is described in [Training Generative Adversarial Networks with
Limited Data](https://arxiv.org/abs/2006.06676). The official
[PyTorch implementation](https://github.com/NVlabs/stylegan2-ada-pytorch)
uses an NVIDIA license restricting the work and derivatives to non-commercial
research or evaluation; redistribution has attribution and license terms.
See its [license](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/LICENSE.txt).
Academic project requirements have not been independently established. No
third-party source or pretrained weights have been integrated.

## Remaining work

The residual experiment below has failed its early visual stability check.
Further research requires diagnosing collapse, a separately validated new
candidate, independent selection seeds and target-device testing before any
integration. The studio and its default model remain unchanged.

## Continuation: independent residual experiment

The preliminary record was committed and pushed as `702f12b`. Academic
permission to incorporate NVIDIA's reference source was not established; no
NVIDIA source was incorporated. The fallback is an independently implemented
conditional residual GAN, not StyleGAN2 or ADA. It uses a two-layer latent
mapping, bilinear upsampling and residual convolution blocks, projection
conditioning in the discriminator, fixed DiffAugment, lazy R1 and generator
EMA. It has no style modulation/demodulation, path-length regularization or
adaptive augmentation. Weights are initialized from scratch.

The complete metadata audit found 5,153 cat, 4,739 dog and 4,738 wild training
images, and 500 validation images per class. All 16,130 JPEGs decode as RGB at
512 x 512; their luminance quantization table prefixes are identical. The
quantization table does not establish the original image quality. No exact
cross-split 64-bit difference-hash matches were found; this limited check
does not rule out near duplicates. Six predetermined examples per class and
split were resized for local inspection with Pillow Lanczos, at
`artifacts/metrics/phase5_2_dataset_audit/`. The training pipeline itself uses
TensorFlow bilinear antialiased resize, so the preview is not a pixel-exact
training preprocessing test. Inspection of the training samples showed varied
poses and framing, including one almost black cat image. No images were removed.
The small visual sample is not a population-wide blur or quality estimate.

The isolated synthetic forward/backward/optimizer benchmark used 20 measured
steps after three warmups; it does not include decoding, DiffAugment, EMA or
R1 and its random images are not evidence of GAN training quality. Results:

| Native size | Batch | images/s | seconds/1,000 | TF peak MiB | Process peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| 128 | 4 | 128.1 | 7.81 | 252 | 1922 |
| 128 | 8 | 73.4 | 13.63 | 452 | 1924 |
| 128 | 16 | 272.6 | 3.67 | 849 | 1923 |
| 256 | 4 | 30.1 | 33.17 | 554 | 2001 |
| 256 | 8 | 117.2 | 8.53 | 1020 | 1953 |
| 256 | 16 | 124.7 | 8.02 | 2111 | 1958 |

Generator/discriminator parameter counts are 2,655,011/1,455,169 at 128 and
2,667,731/1,467,865 at 256. These brief results vary with concurrent activity;
TensorFlow allocator peaks exclude other device allocations. At 128 synthetic
losses became large despite finite gradients, so real-data stability must be
assessed separately. The 256 batch-8 setting was chosen for a real-data smoke
run to leave more headroom than batch 16. Twelve existing ML tests passed.

The native 256 model trained from random initialization for one full AFHQ
epoch (14,630 images): 203.7 seconds, 71.8 images/second, mean generator and
discriminator losses 1.533 and 1.010, mean gradient norms 11.96 and 17.02.
TensorFlow reported 2,448 MiB peak allocation and the sampled total GPU usage
was 6,035 MiB. TensorFlow emitted layout optimizer warnings but the epoch
completed with finite losses. Complete model, optimizers, RNG and epoch state
are in `artifacts/checkpoints/phase5-2-residual-256/state/ckpt-1` (about 60.4
MB); the 10.8 MB EMA archive SHA-256 is
`afc3404e26646979ba51f31c7ad658601914fa2a7a974394f04835be119f3967`.
This is epoch-boundary resumption; it does not claim exact mid-epoch replay.
The epoch-1 EMA grid is abstract and similar across labels and seeds; it is
not a visually competitive model. Matched 32-sample-per-category grids and
native candidate PNGs are in `artifacts/metrics/phase5_2_residual_001_comparison/`.
No KID was calculated for epoch 1. A separate CPU test passed
for both output resolutions, conditioning, gradients and native Keras reload.

### Stopping and final evaluation

The resumed epoch 2 took 224.8 seconds (65.1 images/s), with G/D losses
1.183/1.071 and gradient norms 8.86/14.74. Its EMA grid still showed repeated
abstract patterns across classes and seeds. A graceful stop was requested for
persistent severe collapse; epoch 3 completed before stopping: 203.9 seconds,
71.7 images/s, G/D losses 1.120/1.108, gradient norms 8.17/13.17. Total
processed images: 43,890; epoch-loop time: 632.4 seconds, excluding startup,
benchmarking and evaluation. At that measured rate, another 10 full passes
would take roughly 35 minutes of epoch time, but continuing a collapsed run
would not be justified. The raw and EMA epoch-3 grids both show low diversity
and abstract textures; the visual issue is not merely an EMA display effect.

Complete checkpoint `state/ckpt-3` contains generator, discriminator, EMA,
optimizers, epoch and TensorFlow RNG. The final EMA export is
`generator-ema-003.keras`, SHA-256
`95eddb7453148ec4ca7241bed47b65e52a8786637bde09118e4fedc01ef75028`.
The export loads and generates native 256 x 256 PNGs on Windows CPU. It is a
failed research candidate, not an application artifact or approved model.
Matched 32-input comparisons against epochs 45/50/55/60 are under
`artifacts/metrics/phase5_2_residual_003_comparison/`, with native PNGs kept
separately; the candidate is downsampled only in the clearly labeled grid.

The historical MobileNetV2 protocol, 512 generated and 500 held-out images
per category, gave the following results. `candidate128` is a historical
evaluation directory key; this candidate's actual native output is 256.

| Model | Cat KID | Dog KID | Wild KID | Cat/dog/wild pairwise cosine |
|---|---:|---:|---:|---|
| 64-pixel DiffAugment baseline | 0.5713 | 0.6969 | 0.4953 | 0.582 / 0.488 / 0.528 |
| Residual EMA epoch 3 | 7.6742 | 5.3395 | 7.3458 | 0.955 / 0.963 / 0.971 |

The baseline values differ slightly from earlier reported results; the current
evaluation used the same preprocessing and seed but ran on the GPU. This
observation does not isolate the cause of the small difference. Candidate KID
subset 2.5th–97.5th percentiles were 7.542–7.801, 5.275–5.418 and 7.269–7.419;
these are descriptive subsets, not confidence intervals. Nearest-validation
feature category agreement was 502/512 cats, 502/512 dogs and 0/512 wild;
all wild outputs were assigned to dog by this proxy. It is not an independent
classifier or human assessment. Nearest-training-feature screening of 32
samples per class yielded maximum cosine 0.357/0.358/0.302; this restricted
screen cannot rule out memorization. Metrics, native outputs and screening
grids are under `artifacts/metrics/phase5_2_residual_003_evaluation/`.
The baseline is substantially better visually and quantitatively. No new
model was integrated or promoted, and no independent final-selection seed
evaluation is claimed.

Post-experiment verification passed 13 ML tests and the React production build.
The existing local service continued to report the 64-pixel DiffAugment
epoch-50 model. The Engineering Board item remains In Progress because the
image-quality objective has not been achieved.
