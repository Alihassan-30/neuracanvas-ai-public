# Phase 3.2 native 128-pixel experiment

## Continuation through epoch 45

The R1 branch continued from its complete epoch-40 state through epoch 45. The fixed grid at `highres-r1/samples/epoch-045.png` remains varied and recognizable, with painted textures and malformed details in some images. Its 512-generated/500-held-out MobileNet cat/dog/wild KID was 0.1112/0.2226/0.0894, compared with 0.5698/0.6957/0.4936 for the unchanged 64-pixel baseline in this same protocol. The evaluation and native PNGs are in `highres-r1/evaluation-045-expanded/`. These feature scores alone do not establish visual fidelity or rule out memorization.

The epoch-45 complete state and EMA archive are preserved in `highres-r1/state/ckpt-45` and `highres-r1/generator-ema-045.keras`. The archive SHA-256 is `38ea845a58d93d55ed858c8a51bf3bc9ae3c6016d7e266d8fe269c9c20d14d7c`. The complete checkpoint restored both optimizers at 41,175 updates, and its EMA predictions matched the reloaded native Keras archive exactly on the checked CPU inputs. The 45 epoch-loop durations total 2,847.3 seconds, with mean reported throughput of 236.5 images per second over epochs 2–45. The studio remains on the 64-pixel DiffAugment generator.

## Continuation through epoch 40

The R1 branch was resumed from its complete epoch-30 and epoch-35 checkpoints and reached epoch 40 with finite losses. The native grids at `highres-r1/samples/epoch-030.png`, `epoch-035.png` and `epoch-040.png` show varied animal faces. Some facial details and textures remain distorted or have a painted appearance. The epoch-40 EMA export and full state are preserved at `highres-r1/generator-ema-040.keras` and `highres-r1/state/ckpt-40`. The export SHA-256 is `19d35a759e70c1254efcc11f8987126af43d0d40090c29c0d3051b0fe6ad981c`. Independent CPU loading with `compile=False` matched the restored EMA for the checked inputs with maximum absolute difference 0. Both optimizer counters restored to 36,600.

The 40 epoch-loop durations total 2,525.4 seconds. Mean reported throughput for epochs 2–40 was 237.1 images per second. The device monitor recorded a maximum of 6,231 MiB over 555 samples, including other GPU allocations. Sampling can miss a brief peak.

Under the same 512-generated/500-held-out MobileNet protocol described below, epoch-30 cat/dog/wild KID was 0.2097/0.2966/0.1360, epoch 35 was 0.1568/0.2710/0.1080, and epoch 40 was 0.1299/0.2498/0.1011. In the epoch-40 comparison the deployed baseline scored 0.5698/0.6957/0.4936. These scores are specific to this feature extractor and preprocessing. The results and native PNGs are under `highres-r1/evaluation-030-expanded/`, `evaluation-035-expanded/` and `evaluation-040-expanded/`. The better feature scores do not settle visual quality or memorization. The experimental 128-pixel model has not been promoted, and the studio retains the verified 64-pixel model.

A nearest-validation-feature category proxy agreed with the requested class for 506/462/497 of 512 epoch-40 cat/dog/wild samples, compared with 479/464/449 for the baseline using the same reference and preprocessing. The counts are in `evaluation-040-expanded/category-proxy.json`. This proxy shares features with the KID evaluation and is not an independent classification benchmark. Visual inspection still shows malformed details and a painted appearance in some samples.

The remainder of this document records the initial experiment through epoch 25.

The verified deployment fixes were reviewed, tested and committed as `14aee9b`. The working application remains on the DiffAugment epoch-50 64 × 64 generator, SHA-256 `33fe90f21162c48047ceb72fed6691885165b3f7190f7a3347860b43a0fd342a`. The pilot and earlier baseline artifacts remain available.

## Experiment

The separate model generates native 128 × 128 RGB images from 128 float32 latent values and the existing cat/dog/wild labels. It uses five bilinear upsampling and convolution blocks, class embeddings, batch normalization and tanh output. The discriminator has a class projection. The generator has 1,858,851 parameters and the discriminator 1,870,625. Built-in Keras layers are used throughout. Training used all 14,630 AFHQ training images resized directly to 128 × 128, batch size 16, seed 49, separate Adam optimizers with learning rate 0.0002 and beta values 0.5 and 0.999, and the existing conservative differentiable augmentation. EMA decay was 0.999, including moving batch-normalization statistics.

The first full-data run used the original logistic losses and completed five epochs. Both its raw and EMA grids at epoch 5 showed severe repetition across labels and seeds. Its EMA export and complete training state are retained in `artifacts/checkpoints/highres-128/`. This observation does not establish the cause of collapse.

A separate run changed one factor by adding an R1 real-input gradient penalty, gamma 10, applied every 16 steps with lazy-penalty scaling. It completed 25 epochs and preserved generator, EMA, discriminator, both optimizers, epoch and RNG checkpoints at epochs 5, 10, 15, 20 and 25 under `artifacts/checkpoints/highres-r1/state/`. The epoch-25 EMA generator was exported in native Keras format at `artifacts/checkpoints/highres-r1/generator-ema-025.keras`, SHA-256 `91922fa830aeef9e9dc0ab2ffae8e58145455e34541b6215fc18c800d6e37968`. It is an experimental archive with a 128-pixel contract and has not been installed into the 64-pixel application. Continuing the R1 run uses the WSL2 training environment and `bash ml/gan/training/highres-wsl2.sh --run artifacts/checkpoints/highres-r1 --epochs 30 --batch-size 16 --r1-gamma 10 --resume`.

## Runtime and GPU

The first full-data non-R1 epoch took 108.6 seconds including tracing. Subsequent epochs averaged 247.3 images per second, and the five epoch-loop times totaled 345.2 seconds. TensorFlow's largest reported epoch peak was 2,079 MiB. The R1 branch's 25 epoch-loop times totaled 1,578.7 seconds, with a mean of 234.9 images per second across epochs 2–25. TensorFlow's largest reported epoch peak was 2,180 MiB. The sampled device-level maximum was 5,968 MiB over 346 observations, including desktop and other GPU allocations. Epoch-end device readings and TensorFlow figures are in each run's `metrics.csv`; the R1 device samples are in `gpu-usage.csv`. Sampling may miss a short-lived peak. TensorFlow logged a layout-optimizer warning and continued with finite losses and gradients.

## Five-epoch inspections

The R1 EMA samples at epoch 5 were varied but abstract. At epoch 10 they began to resemble faces, with pronounced contour artifacts. At epochs 15, 20 and 25, the fixed grids contained recognizable animal faces and more visible structure, but artificial outlines, unnatural texture, misshapen eyes and inconsistent anatomy remained. Native PNG grids are in `highres-r1/samples/epoch-005.png`, `epoch-010.png`, `epoch-015.png`, `epoch-020.png` and `epoch-025.png`. The unregularized epoch-5 raw and EMA grids are also retained.

## Held-out comparison

For a direct comparison, both the deployed 64-pixel generator and each 128-pixel EMA export used the same seed and labels. The frozen ImageNet MobileNetV2 96-pixel feature extractor was used only for evaluation. Each class used all 500 held-out validation images. Real images were decoded as RGB, resized with antialiasing to 128 and then to the extractor input. Generated outputs were resized from their native 64 or 128 size to the extractor input. Original generated PNGs are stored at native size. The grids place the native 64-pixel images on padded cells and the native 128-pixel images on full-size cells. This resampling is solely feature-extractor preprocessing and does not add detail to the generator output.

The first three comparisons used 128 generated images per class. The final comparison used 512 generated images per class. KID is unbiased polynomial MMD on MobileNetV2 features and is not directly comparable with Phase 3.1 values, because the held-out image preprocessing differs. FID was not computed.

| Model and milestone | Cat KID | Dog KID | Wildlife KID | Generated per class |
| --- | ---: | ---: | ---: | ---: |
| Deployed 64-pixel baseline | 0.5965 | 0.6779 | 0.5258 | 128 |
| 128-pixel unregularized, epoch 5 | 6.9722 | 7.8561 | 6.9942 | 128 |
| 128-pixel R1, epoch 5 | 6.8191 | 5.7058 | 8.4046 | 128 |
| 128-pixel R1, epoch 10 | 1.3599 | 0.8624 | 1.4248 | 128 |
| 128-pixel R1, epoch 15 | 0.4557 | 0.5048 | 0.3909 | 128 |
| Deployed 64-pixel baseline | 0.5698 | 0.6957 | 0.4936 | 512 |
| 128-pixel R1, epoch 20 | 0.3974 | 0.3957 | 0.2231 | 512 |
| 128-pixel R1, epoch 25 | 0.2791 | 0.3148 | 0.1725 | 512 |

For the expanded epoch-25 evaluation, the 2.5th–97.5th percentiles of 100 repeated without-replacement 128-image subsets were 0.2485–0.3173 for cat, 0.2811–0.3513 for dog and 0.1507–0.2070 for wildlife. These are descriptive subset ranges, not confidence intervals. All metrics, comparison grids and original images are under the relevant `evaluation-005/`, `evaluation-010/`, `evaluation-015/`, `evaluation-020/`, `evaluation-020-expanded/` and `evaluation-025-expanded/` directories. The unregularized run has its own `evaluation-005/`.

The epoch-25 R1 feature scores improved over the baseline in this protocol, and the 128-pixel model shows variation across the fixed inputs. A nearest-validation-feature category proxy matched the requested cat/dog/wild labels for 499/465/484 of 512 candidate samples, compared with 479/464/449 for the baseline in the same setup. The proxy uses the same MobileNet features and is not an independent classification benchmark. The inspected examples still have conspicuous contour artifacts and facial defects. These samples and feature distances do not establish high-fidelity quality or absence of memorization. The 128-pixel model was not promoted. The existing backend currently validates the 64-pixel contract, so a future release would also require explicit 128-pixel contract support and API/browser verification.

## Verification

The 128-pixel generator round-trip test passed using `keras.models.load_model(..., compile=False)`. The trained epoch-15 checkpoint restored both optimizer counters at 13,725 and matched its EMA archive exactly on fixed CPU inputs. The epoch-20 and epoch-25 checkpoints restored counters at 18,300 and 22,875 respectively, and their reloaded EMA predictions matched exactly on the checked inputs. The existing application remained available with its original checksum during the experiments. Native macOS and ThinkPad execution remain unverified.
