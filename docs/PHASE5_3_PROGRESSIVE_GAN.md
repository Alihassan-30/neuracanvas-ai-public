# Phase 5.3: collapse diagnosis and progressive-resolution research

Research branch based on `f38bcf6`. This is an experimental investigation;
the default 64-pixel model and application registry are unchanged.

## Diagnosis of the Phase 5.2 residual run

Raw and EMA grids for epochs 1 and 3 both contain repeated abstract patterns.
On 24 fixed normal latent vectors per category, epoch-3 raw mean absolute pixel
differences between paired seeds were 0.087, 0.094 and 0.099 on the [-1,1]
scale; EMA values were 0.076, 0.064 and 0.063. The raw generator changes with
the label: cat versus dog at the same noise has mean absolute difference
0.618 at epoch 3, versus 0.141 for EMA. This shows conditioning has an effect,
not that its semantics or the gradients are correct. A small unaugmented
validation sample gave mean discriminator real logit -0.725; the first four
raw generated examples per category gave mean fake logits -1.436, -1.306 and
-1.187. These are post-training measurements, not training-time trajectories.
Full measurements: `artifacts/metrics/phase5_3_collapse_diagnostics.json`.

Both networks received integer class IDs; the generator concatenated class
embedding to 128 normal latent values and the discriminator used projection
conditioning. Generator/discriminator learning rates were both 0.0002 with
Adam beta 0.5/0.999. Keras default initializers, unscaled residual additions,
bilinear upsampling, average-pooling downsampling, tanh output and [-1,1]
RGB normalization were used. R1 gamma 10 was applied every 16 steps, scaled
for lazy application; EMA decay 0.999 began at the raw initial weights. Fixed
DiffAugment was used on both real and fake; mixed precision was not enabled.
The 256 run used batch 8. Gradient and loss histories were finite but do not
prove stable learning. The available evidence does not isolate a root cause:
initialization, unscaled residuals, training balance, augmentation and R1
remain hypotheses. EMA alone cannot explain the raw-model patterns.

## Starting point and design

Epoch 50 of the independently trained R1 model is the working starting point:
the existing matched grids show varied, recognizable animals with some clearer
dogs, though malformed details and painted textures remain. Epoch 60 had the
lowest measured KID but documented raw-weight visual deterioration; it was
not selected on that basis. Full epoch-50 generator, EMA, discriminator and
optimizer checkpoint state exists. Raw and EMA are restored separately. The
modified architecture starts new optimizer states: this is not exact training
continuation.

The independently written transition wraps the original 128 generator. Its
old route bilinearly enlarges its RGB output; a new convolutional RGB route
is blended by alpha. The discriminator blends a box-filtered 128 input with a
new learned 256-pixel convolution/downsample route, then calls the original
conditional discriminator. These simple RGB wrappers are not a reproduction
of the full progressive GAN architecture in [Karras et al.](https://arxiv.org/abs/1710.10196).
At alpha zero output is explicitly enlarged 128-pixel generation, not learned
256 detail. Per-layer shapes and SHA-256 weight digests are saved locally in
`artifacts/checkpoints/phase5-3-progressive-box/transfer.json`. Restoration
checks passed and EMA weights matched the epoch-50 archive exactly; zero-alpha
generator and discriminator checks both had maximum absolute error 0.

The initial antialiased bilinear discriminator downsample could not be used
with R1: TensorFlow reported a missing second derivative for
`ScaleAndTranslateGrad`. The research wrapper uses differentiable 2x2 average
pooling as a box low-pass filter instead. The unsuccessful initial smoke
directory is preserved separately.

The successful 256-image GPU smoke used 8-image batches, gamma 10 R1 every
16 steps, fixed DiffAugment, EMA 0.999 and a 65,536-image linear fade. Its
9.13-second step loop measured 28.0 images/s, TF allocator peak 2,591 MiB,
G/D loss 0.924/1.119, gradient norms 3.37/9.29 and real/fake logits
0.425/-0.374. A 60–90 minute training-only extrapolation is approximately
101k–151k images before initialization and evaluation overhead; this short
smoke is not a throughput guarantee. First EMA and raw images remain varied
and recognizable, but alpha was only 0.0039.

The next gated milestone completed 4,096 additional images (4,352 total) in
46.8 seconds, 87.6 images/s, TF peak 2,544 MiB, G/D losses 1.156/1.014,
gradient norms 7.24/14.53 and real/fake logits 0.789/-0.718. Alpha reached
0.0664. EMA samples remained similar to the source while raw samples showed
strong color shifts and damaged facial details relative to the initial gate;
raw source images already had some defects, so causation is not established.
Under the visual-regression gate, transition training stopped. The 4,352-image
checkpoint, raw/EMA sample grids and fixed-alpha research-only Keras export
remain in `artifacts/checkpoints/phase5-3-progressive-box/`. CPU export and
reload differed from the checkpoint model by at most 1.79e-7 on tested inputs.
Alpha remains small; this experiment has not demonstrated learned 256 detail.

## Controlled 128-pixel fallback

Both arms forked `highres-r1/state/ckpt-50`, restoring the raw/EMA generators,
discriminator, Adam states, counters and training RNG. The architecture,
batch size 16, fixed DiffAugment, R1 gamma 10 every 16 steps, generator
learning rate 0.0002, seeds and epoch-51 training data order were held fixed.
The only intended change was discriminator learning rate 0.0002 (control)
versus 0.0001. This is a diagnostic hypothesis, not a demonstrated causal fix.
Each arm processed 14,630 training images. Control epoch 51 took 82.2 seconds
at 177.9 images/s, G/D losses 0.855/1.254; lower-D-LR took 69.7 seconds at
209.8 images/s, G/D losses 0.861/1.236. Timing differs with system activity.
The EMA grids remain visually close after one epoch and do not establish a
meaningful improvement. Complete separate checkpoints and exports are under
`artifacts/checkpoints/phase5-3-control-128/` and
`artifacts/checkpoints/phase5-3-lower-dlr-128/`.

## Independent-seed evaluation

Seed 53103, distinct from the previous 32049 evaluation and training sample
seed 49, produced 512 inputs per category against all 500 held-out real images
using the existing MobileNetV2 KID protocol. Real inputs used antialiased
bilinear resize to 128 then 96; generated images were resized from their native
size to 96. KID and pairwise feature cosine (higher cosine suggests less
diversity, not necessarily collapse) are:

| Model | Cat KID | Dog KID | Wild KID | Cat/dog/wild cosine |
|---|---:|---:|---:|---|
| DiffAugment 64 | 0.5718 | 0.6773 | 0.4858 | 0.577 / 0.484 / 0.529 |
| R1 EMA 128 epoch 50 | 0.0981 | 0.2149 | 0.0705 | 0.575 / 0.411 / 0.484 |
| 128 unchanged control epoch 51 | 0.0931 | 0.1965 | 0.0706 | 0.575 / 0.405 / 0.485 |
| 128 lower D learning rate epoch 51 | 0.0964 | 0.2034 | 0.0721 | 0.576 / 0.408 / 0.487 |
| Progressive 256 EMA, alpha 0.0664 | 0.1052 | 0.2314 | 0.1029 | 0.584 / 0.413 / 0.503 |

The progressive result is a mostly enlarged low-resolution pathway, not
evidence of learned 256-pixel detail. All models retain anatomical defects,
soft/painted textures and some category ambiguity. The independent-seed
matched grids show no convincing improvement from the new experiments; the
lower-D-LR result does not outperform the unchanged control across categories.
These feature scores do not prove realism or absence of memorization. The
complete metrics, per-image native PNGs and 100 subset ranges are stored in
`artifacts/metrics/phase5_3_final_{128,control,fallback,progressive}/`.

Blinded 32-image-per-category grids and a separate answer key are under
`artifacts/metrics/phase5_3_final_blinded/`. The native 64-pixel images are
centered without upscaling, 128-pixel images are native, and 256-pixel images
are reduced to 128 for the grid only. This reveals the 64-pixel row by its
size, so the presentation is not fully blinded by resolution. No experimental
model has been integrated or promoted.

Nearest-validation-feature category agreement (cat/dog/wild out of 512) was
505/472/486 for the R1 starting point, 507/474/491 for the unchanged control,
508/472/488 for lower D learning rate and 509/464/481 for the progressive
snapshot. This is a feature proxy, not independent classification. Screening
32 generated images per category against cached training features found maximum
cosines 0.852/0.796/0.848, 0.850/0.774/0.846, 0.860/0.789/0.846 and
0.864/0.775/0.848 respectively. These limited feature screens cannot establish
absence of memorization. Per-sample matches and visual pairs are retained in
each evaluation directory.

The full ML suite passed 14 tests, including zero-fade equivalence and the
R1 second derivative test; the React production build passed. TensorFlow
emitted layout optimizer warnings during training while completing with finite
losses. The 64-pixel default remained installed and the new model was not
registered. The experimental checkpoint's training counter, fade values,
models, optimizer state and RNG are recorded, but input iterator position is
not checkpointed, so bitwise exact continuation is not claimed. The next
research step is to analyze transition stability and compare the raw model to
a same-duration unmodified 128-pixel run before selecting further changes.
