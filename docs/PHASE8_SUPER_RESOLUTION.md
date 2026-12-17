# Phase 8: 2× CNN super-resolution research

## Data and architecture

AFHQ train photos are the sole training data. Each RGB image is center-cropped
to a square, antialiased bicubic-resized to 256×256 and normalized to [0,1].
The 128×128 input is antialiased bicubic-downsampled from that exact target.
During training, a stateless horizontal flip is applied to the high-resolution
image before constructing its low-resolution pair. No new data or GAN training
is used.

The existing 1,500 AFHQ validation photos were assigned by the parity of the
first 32 bits of each image SHA-256 to SR tuning (749: cat 249, dog 250,
wild 250) or SR evaluation (751: cat 251, dog 250, wild 250). Matching bytes
remain in one split; there were no validation duplicates and no exact byte
matches between train and validation. Perceptual or re-encoded duplicates are
not ruled out. These photos were used in previous GAN evaluations; the SR
evaluation split was held back from SR checkpoint selection, but is not an
untouched project-wide test set. The local manifest and separate per-file
training SHA-256 sidecar are in `data/processed/sr/` and excluded from Git.
The [pre-training pair preview](../artifacts/generated/phase8-sr/training-pairs.png)
shows native 128-pixel inputs next to their 256-pixel targets.

The 84,995-parameter model uses serializable built-in Keras layers. The final
reconstruction convolution is initialized to zero so the initial model equals
clipped bicubic interpolation. Four convolutional residual blocks learn
features at low resolution; nearest upsampling followed by a learned
convolution reconstructs a residual, which is added to a bicubic skip.
Output is clamped to [0,1]. The loss is MAE; no adversarial or perceptual
loss is used.

```mermaid
flowchart LR
  A[128×128 RGB, 0–1] --> B[32-channel convolution]
  B --> C[Four residual convolution blocks]
  C --> D[2× upsample and learned convolution]
  D --> E[RGB residual convolution]
  A --> F[Bicubic 2× skip]
  E --> G[Add and clamp]
  F --> G
  G --> H[256×256 RGB, 0–1]
```

The isolated WSL2 RTX 3070 Ti run uses Adam at 0.0001, batch 8, an initial
20-epoch ceiling, a 2,700-second training cap and early stopping after three consecutive
non-improving tuning MAEs. Full TensorFlow checkpoints retain model, optimizer,
epoch, best value, patience counter and TensorFlow RNG; `.keras` archives are
saved per completed epoch. Epoch-boundary restoration is supported; a
mid-epoch dataset iterator is not captured. GPU smoke testing measured about
378 synthetic images/s and a 470 MiB TensorFlow allocator peak after warmup,
with nonzero gradients and checkpoint restore. These are synthetic figures and
exclude image decoding and other GPU allocations. An earlier synthetic smoke
using an already-upsampled target had zero gradient; it was discarded and is
not treated as evidence of training.

After the initial run reached epoch 20, the user explicitly requested that
training continue. The epoch-20 full state was restored for up to five more
epochs with a 1,500-second remaining-run limit; the prior 20 epoch loops used
1,027.2 seconds, so the combined allowed loop time remains below 45 minutes.
The checkpoint includes the RNG, but exact mid-epoch data replay is not claimed.

## Training and evaluation results

Training completed 25 epochs and 365,750 training image presentations in
1,312.3 seconds of recorded epoch loops, including tuning validation (about
21.9 minutes). The overall rate was approximately 279 training images/s.
The largest recorded TensorFlow allocator peak was 1,045.3 MiB; an
`nvidia-smi` snapshot during training showed 3,385 of 8,192 MiB in use across
the device, not a complete peak and not solely this process. Training and
tuning losses are recorded in `artifacts/checkpoints/phase8-sr/metrics-*.json`;
the [training curve](../artifacts/generated/phase8-sr/training-curve.png) shows
the full history. Epoch 25 was selected solely by lowest tuning MAE, 0.0133403.
The exact selected archive is `artifacts/checkpoints/phase8-sr/sr-025.keras`,
SHA-256 `977ca3584ac7f0c5eafcee40b7bb8145e60d0125e073f54897284a7aa6d39895`.

On the held-back SR evaluation split, metrics are per-image means on [0,1]
RGB values. Both bicubic and CNN predictions were clipped to [0,1] before
comparison with the same target. Timings are native Windows CPU eager
single-image calls and include framework overhead but exclude disk I/O.

| Category (photos) | Method | PSNR dB ↑ | SSIM ↑ | MAE ↓ | Seconds/image |
|---|---|---:|---:|---:|---:|
| Cat (251) | Bicubic | 31.391 | .8849 | .01747 | .00069 |
| Cat (251) | CNN | 33.469 | .9243 | .01409 | .04262 |
| Dog (250) | Bicubic | 33.708 | .9172 | .01354 | .00066 |
| Dog (250) | CNN | 35.786 | .9437 | .01093 | .04144 |
| Wild (250) | Bicubic | 30.922 | .8937 | .01972 | .00067 |
| Wild (250) | CNN | 33.126 | .9311 | .01542 | .04156 |

PSNR and MAE improved on all 751 paired evaluation photos in this particular
split. Their per-category mean PSNR improvements were 2.079, 2.078 and
2.204 dB respectively. The [cat](../artifacts/metrics/phase8-sr-final/cat-photo-example.png),
[dog](../artifacts/metrics/phase8-sr-final/dog-photo-example.png) and
[wild](../artifacts/metrics/phase8-sr-final/wild-photo-example.png) photo grids
show one example each: native input, bicubic, CNN, and actual target. These
examples are illustrations; the table covers the entire evaluation split.

The original 128×128 specialist GAN images and their bicubic and CNN versions
for **every seed 42–57** are in `artifacts/metrics/phase8-sr-final/{cat,dog,wild}/`.
The native-size [cat](../artifacts/metrics/phase8-sr-final/cat-gan-grid.png),
[dog](../artifacts/metrics/phase8-sr-final/dog-gan-grid.png) and
[wild](../artifacts/metrics/phase8-sr-final/wild-gan-grid.png) grids present
all 16 seeds per category without cherry-picking. There is no ground-truth
256-pixel GAN image, so no PSNR or SSIM is claimed for generated outputs.
These same seeds were inspected at early training milestones as a development
preview; they are not a blinded or independent visual test.

The CNN changed GAN pixels by a mean absolute 0.00459, 0.00364 and 0.00684
on the [0,1] scale for cat, dog and wild compared with bicubic. Mean absolute
Sobel responses increased from .09862 to .10813, .08996 to .09657, and
.14403 to .15799, respectively; edge response is not evidence of true detail.
After antialiased downsampling to 128 pixels, mean absolute differences from
the GAN input were .00047, .00043 and .00063 for CNN, versus .00327, .00262
and .00473 for bicubic. These are descriptive measurements, not ground-truth
accuracy. The generated samples mostly retain the same composition, colors,
and existing malformed facial features; changes are subtle edge emphasis.
No prominent checkerboard artifacts were observed in these grids, but this is
not a comprehensive artifact or hallucination assessment.

The chosen Keras archive loaded on native Windows CPU and its result exactly
matched both a repeated call and the restored TensorFlow checkpoint on a
fixed test tensor. Twenty warmed single-image calls averaged 0.0448 seconds
(95th percentile 0.0502 seconds) in one run. The final evaluation process
peaked at 409 MiB working set, including TensorFlow and loaded GANs; it is not
an isolated incremental SR memory figure. CPU timing and memory will vary.

## Acceptance decision and tests

**Do not integrate yet.** Reconstruction on the held-back photographs is
better than bicubic, but the observed changes in the 48 fixed GAN portraits
are too subtle to establish the requested meaningful visual improvement.
This is an engineering visual judgment, not a blinded human preference study.
The model cannot recover verifiable missing GAN details or fix malformed
anatomy. It remains a local research checkpoint and is not registered as an
enhancement engine. No further training experiment was started.

Nineteen ML tests passed, including paired preprocessing and portable Keras
serialization; the isolated React production build passed. Existing GAN batch,
specialist routing and browser regressions passed on an independent staging
server. One concurrent browser run timed out during a history check; the same
test passed when rerun separately. The stable and prior experimental services
were not restarted. SR API, batch, download and browser-enhancement tests are
not applicable because the acceptance gate prevented that integration. The
staging server used for GAN regression is not an SR integration endpoint.
The SR inference requires the existing compatible TensorFlow/Keras and model
archive locally; native macOS and the target ThinkPad were not tested.
