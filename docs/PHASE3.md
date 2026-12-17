# Phase 3 training and evaluation

This records the Phase 3 release decision. Phase 3.1 subsequently selected a DiffAugment candidate. See [Phase 3.1](PHASE3_1.md) for the active artifact and rollback.

## Baseline and preservation

The baseline continued from the complete epoch-25 TensorFlow checkpoint, including generator, discriminator, both Adam optimizers, epoch counter and random generator. The original configuration matched before restoration. The trainer restored the checkpoint with TensorFlow's object-match assertion. Checkpoints at epochs 15, 20 and 25 were copied to `artifacts/checkpoints/full-baseline/state-phase2/` before checkpoint rotation. The epoch-75 state is in `state-phase75/`. TensorFlow stores some shared model variables under optimizer paths, so individual checkpoint key prefixes alone do not describe the full object graph.

The existing checkpoint manager retains its latest three training states. Consequently the epoch-50 generator export is available, while its complete optimizer checkpoint was rotated during the run. Exports at each five-epoch interval remain available.

Training used the existing 64 × 64 architecture, latent dimension 128, batch size 32, seed 49, Adam learning rate 0.0002, beta values 0.5 and 0.999. The original pilot remains at `artifacts/checkpoints/pilot-12-epochs.keras`, SHA-256 `983d42cb56d2fc0a98d8e7991e1e872a37647cae26af5225af08c25857d0b29d`. The epoch-25 export remains at `full-baseline/generator-025.keras`, SHA-256 `44ef41b964f15c4ea65e1c49917e97e0d4ed720a620d6e480b80ded71c5079a7`.

## Training results

The baseline completed cumulative epochs 50, 75 and 100. Its epoch-loop durations total 1,762.8 seconds for epochs 26–100 and 2,231.3 seconds for epochs 1–100. These measurements exclude some checkpoint, sample-writing and startup time. The first phase-3 epoch took 28.7 seconds, later training epochs generally took around 21–23 seconds. A partial device-level monitor recorded 137 observations, with a peak of 4,310 MiB GPU memory in use and 57 °C. Device memory includes desktop processes. Raw observations are in `gpu-usage.csv`.

Losses and gradient norms remained finite. Generator/discriminator loss moved from 2.69/0.54 at epoch 25 to 4.51/0.33 at epoch 50, 7.96/0.26 at epoch 75 and 3.39/0.39 at epoch 100. Generator gradient norms remained nonzero. The increasing loss gap is consistent with discriminator pressure but does not establish vanishing gradients. The fixed wildlife grid became nearly identical at epoch 75. By epoch 100, all three rows showed repeated images. Feature diversity and KID below support a severe collapse. The later decline in generator loss accompanied worse samples.

## Evaluation protocol

The independently trained GAN was evaluated using a frozen ImageNet-pretrained Keras MobileNetV2 1.0 feature extractor, 96 × 96 input and global-average pooling. The separately downloaded evaluation weights have SHA-256 `8b474d1d1d281884fdbae8a4ff671a6c8edbbb62605cfbf6c7e827424bf91739`. Real images used the original held-out AFHQ validation split, 500 per class. Both real and generated images use the same RGB scaling and feature-extractor resize. KID here is unbiased cubic polynomial MMD on 1,280-dimensional MobileNetV2 features, using 128 fixed latent samples per class, gamma 1/1280 and offset 1. The same latent inputs and 32 additional seeded samples were used for every model. The reported values are specific to this feature extractor and are not directly comparable to conventional Inception KID. No FID or confidence intervals were calculated. Sampling uncertainty and ImageNet feature bias limit the conclusions.

| Model | Cat KID | Dog KID | Wild KID | Cat / dog / wild mean pairwise feature cosine |
| --- | ---: | ---: | ---: | --- |
| Pilot | 4.621 | 4.214 | 4.232 | 0.757 / 0.773 / 0.767 |
| Epoch 25 | 0.662 | 0.631 | 0.418 | 0.547 / 0.500 / 0.574 |
| Epoch 50 | 0.477 | 0.526 | 0.337 | 0.576 / 0.479 / 0.529 |
| Epoch 75 | 0.995 | 0.948 | 7.486 | 0.624 / 0.514 / 0.863 |
| Epoch 100 | 9.983 | 8.849 | 2.956 | 0.987 / 0.987 / 0.995 |

The epoch-50 grid shows varied, generally recognizable animals. Blur, imperfect facial structure and some ambiguous class examples remain. Its same-noise cross-class mean cosine was 0.497 versus 0.528 within class, and visual differences between class-conditioned rows show conditioning has an effect. Neither statistic establishes classification accuracy or rules out ignored conditioning on individual inputs. High epoch-100 within-class cosine and visually repeated images together indicate collapse. Diversity statistics from 128 samples cannot prove its absence elsewhere.

Original PNGs, 32-image comparison grids per class, metrics, and the evaluation configuration are under `full-baseline/phase3-evaluation/`. Each model/class directory contains 128 fixed-latent and 32 additional seeded PNGs. `metrics.json` records exact values and artifact hashes.

## Memorization screen

The same frozen feature extractor compared 32 fixed samples per class with all 14,630 training images, within their respective classes. The highest candidate cosine similarities were 0.836 for cat, 0.784 for dog and 0.832 for wildlife. Inspecting the highest-scoring candidate pairs showed shared poses and animal features with visible differences. Grids named `nearest-050-{cat,dog,wild}.png` place generated images on the left. `neighbors.json` records every match and score. Feature similarity is not a proof of copying or its absence, and this limited sample does not rule out memorization.

## One-factor experiment

An isolated run restored the complete epoch-25 checkpoint and continued through epoch 35 with the discriminator learning rate changed to 0.0001. The generator rate and other settings were unchanged. Its ten epoch-loop durations total 223.8 seconds. At epoch 35, KID for cat/dog/wild was 0.548/0.501/0.349, versus 0.547/0.575/0.344 for the baseline at the same epoch. Dog improved under this metric and cat and wildlife were similar. The short experiment does not establish whether the change prevents the later collapse. Artifacts are in `artifacts/checkpoints/discriminator-lr-experiment/`.

## Release and verification

Epoch 50 was selected using the combined visual, class, diversity, feature-distance and nearest-neighbor evidence. The epoch-50 archive remains at `full-baseline/generator-050.keras` and was copied to the default `artifacts/checkpoints/gan_generator.keras`. Both have SHA-256 `5271c743584667c643da6f6c67deca4860e74fa6b533cf77f41fbe76dfded207`. To roll back, set `GAN_CHECKPOINT` to `artifacts/checkpoints/pilot-12-epochs.keras` and restart the API.

The candidate loaded in the independent CPU environment with `keras.models.load_model(..., compile=False)`. Predictions matched the pre-export CPU reference with maximum absolute error 0. Outputs were finite, shaped 64 × 64 × 3, and in the expected range. A fresh FastAPI process using the default artifact generated repeatable PNGs for all three classes and served training metrics, checkpoint information, evaluation metrics and sample images. The existing serialization regression and the polynomial MMD test passed. Native macOS and native Windows execution remain unverified.

The API provides `/api/model`, `/api/training/metrics`, `/api/training/checkpoints`, `/api/training/evaluation` and `/api/training/samples/{epoch}`. Metrics and models are local artifacts and are excluded from Git.
