# Phase 2 baseline record

This is the Phase 2 record. Phase 3 subsequently promoted the epoch-50 generator to the default application path. See [Phase 3](PHASE3.md) for the current release and rollback.

The epoch-25 generator is a candidate for demonstration evaluation. The existing application default remains the 12-epoch pilot. Both archives are local, excluded from Git, and the pilot is also preserved at `artifacts/checkpoints/pilot-12-epochs.keras`.

## Architecture and data

The generator concatenates an embedded class with 128-dimensional noise and outputs 64 × 64 RGB through tanh. The discriminator uses a class embedding and image-feature projection. Each network has its own Adam optimizer and gradient tape. Training images are decoded as RGB, bilinearly resized with antialiasing, cast to float32 and scaled to [−1, 1]. The API reads the class order from the same model contract used in training. The React studio reads it from the API. The 128-dimensional input preserves compatibility with the pilot and inference contract.

The original AFHQ archive contains 5,153 cat, 4,739 dog and 4,738 wild training images, plus 500 validation images per class. The audit decoded all images successfully and detected no byte-identical files across splits. This is an exact-hash check and does not detect re-encoded or visually similar duplicates. The validation split was excluded from training. The loader checked finite float32 values, image shape and range for all 14,630 training images at 1,885 images per second in one CPU measurement.

## Run

Seed 49, batch size 32, Adam learning rate 0.0002, beta values 0.5 and 0.999. WSL2 detected the RTX 3070 Ti and cuDNN. A GPU observation during training showed 4,312 MiB in use, including other desktop GPU processes. The initial epoch took 21.2 seconds. The recorded epoch-loop times total 468.4 seconds across 25 epochs. Wall time was longer because of dataset scanning, artifact writes and one deliberate interruption to cache the file list. The run resumed from its epoch-12 checkpoint with both optimizer states. A separate small GPU run successfully restored its epoch-1 checkpoint and continued to epoch 2.

Epoch 1 generator and discriminator losses were 0.954 and 1.214. At epoch 25 they were 2.691 and 0.536. Losses and recorded gradient norms remained finite. The divergence warrants further observation and loss values alone do not determine model quality. A planned GPU run reached epoch 25 without an out-of-memory failure.

The run directory is `artifacts/checkpoints/full-baseline/`. It contains `config.json`, `metrics.csv`, TensorBoard events, sample grids and original sample PNGs for every epoch. `samples/comparison-{cat,dog,wild}.png` compares fixed inputs in rows for the pilot and epochs 5, 15 and 25. Resumable TensorFlow checkpoints retain the latest three states. Generator exports are saved separately at checkpoint epochs.

To resume the same run in the WSL2 training environment, use `bash ml/gan/training/baseline-wsl2.sh --epochs 50 --resume` from the repository root. Stop with Ctrl+C to request a checkpoint after the current epoch. The new `/api/training/metrics` endpoint returns the actual epoch records as JSON for a future analytics view.

## Evaluation and candidate

The epoch-25 grid shows recognizable examples across all classes and variation among the four fixed inputs per class. Blur, distortions and imperfect faces remain. These samples are too few to establish overall realism or rule out mode collapse. The four generated samples per class were compared with every training image using 32 × 32 RGB pixel mean squared error. Nearest-image grids are in `evaluation/{cat,dog,wild}-nearest.png`, with generated images on the left. The cat comparisons do not show an obvious pixel-level copy on visual inspection. Pixel distance is sensitive to alignment and color and cannot establish the absence of memorization. Mean pairwise pixel MSE was 0.0754 for cats, 0.1020 for dogs and 0.0623 for wildlife. Details and filenames are in `evaluation/pixel-comparison.json`. FID and KID were not calculated, so no distribution-level comparison is claimed.

The candidate is `artifacts/checkpoints/full-baseline/generator-025.keras`, SHA-256 `44ef41b964f15c4ea65e1c49917e97e0d4ed720a620d6e480b80ded71c5079a7`. It uses input shapes `(None, 128)` and `(None, 1)`, class order cat, dog, wild, a tanh output and 64 × 64 × 3 images. Independent CPU reload using `compile=False` matched the embedded pre-export CPU reference with maximum absolute error 0. A CPU check confirmed finite outputs within [−1, 1], and FastAPI returned RGB PNGs for all three classes using the candidate. The existing CPU serialization regression test passed. Native macOS and native Windows deployment remain unverified.
