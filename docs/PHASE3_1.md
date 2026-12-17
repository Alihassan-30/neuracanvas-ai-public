# Phase 3.1 GAN stability and quality

## Preservation and training

The verified Phase 2/3 source, documentation and earlier quality audit were recorded in Git commit `d558cb1`. Dataset files, generated images and model weights remain outside Git. The previous active baseline is preserved at `artifacts/checkpoints/full-baseline/generator-050.keras`, SHA-256 `5271c743584667c643da6f6c67deca4860e74fa6b533cf77f41fbe76dfded207`. The pilot remains at `artifacts/checkpoints/pilot-12-epochs.keras`, SHA-256 `983d42cb56d2fc0a98d8e7991e1e872a37647cae26af5225af08c25857d0b29d`. The baseline epoch-50 generator does not contain its lost discriminator and optimizer state. No claim of recovering that state is made.

The trainer now retains all saved TensorFlow states. The isolated DiffAugment branch retained complete states at epochs 26, 28, 30, 35, 40, 45 and 50. Restoring epoch 50 recovered both networks, optimizer counters of 22,900 each and the epoch counter. The restored generator matched its exported archive.

The reduced-discriminator-rate branch restored its complete epoch-35 state with generator and discriminator learning rates of 0.0002 and 0.0001. It continued and was stopped after epoch 40 when fixed grids showed severe collapse. It retained complete epoch-35 and epoch-40 checkpoints. At epoch 40 its expanded cat/dog/wild KID was 7.788/5.834/5.253, with mean within-class feature cosine 0.946/0.917/0.950. It was not continued to 50, 75 or 100.

The DiffAugment experiment branched from the complete baseline epoch-25 state. The architecture, class order, latent dimension 128, batch size 32, seed 49 and 0.0002 learning rates remained the same. It used conservative independent per-image color perturbations, translations up to two pixels and a 7 × 7 cutout for both real and generated discriminator inputs. The policy follows the principle in [Differentiable Augmentation for Data-Efficient GAN Training](https://arxiv.org/abs/2006.10738). Augmentation was confined to discriminator inputs during training. A fixed-seed gradient and reproducibility test passed, and inspected augmented examples remained recognizable in `artifacts/checkpoints/diffaugment-example.png`. Three samples do not establish that every augmentation preserves every detail.

The smoke epoch 26 took 111.2 seconds. A subsequent equivalent batched translation replaced the per-image translation after epoch 28. Their outputs matched exactly for a fixed input and RNG state, and gradients passed. Remaining epochs generally took around 18–22 seconds after initialization. Epochs 26–50 totaled 799.1 seconds of measured epoch-loop time, excluding startup and artifact writes. TensorFlow logged a layout-optimizer warning and continued. Losses and gradient norms remained finite through epoch 50. Exports and state are in `artifacts/checkpoints/diffaugment-experiment/`.

## Expanded comparison

The same frozen ImageNet MobileNetV2 feature extractor and preprocessing as Phase 3 were used, with all 500 held-out real images and 512 generated images per class. Every candidate used the same latent seed. Full KID is unbiased polynomial MMD. The ranges below are 2.5th–97.5th percentiles from 100 repeated without-replacement subsets of 128 real and 128 generated images. They describe subset variability and are not confidence intervals for the full data-generating process. This is a MobileNet-based KID, so scores should not be compared numerically with conventional Inception KID or the earlier 128-generated-sample protocol.

| Model | Cat KID (subset range) | Dog KID (subset range) | Wildlife KID (subset range) |
| --- | --- | --- | --- |
| Baseline epoch 50 | 0.4515 (0.3415–0.5203) | 0.5165 (0.4574–0.5879) | 0.3210 (0.2783–0.3708) |
| Reduced discriminator rate, epoch 35 | 0.5509 (0.4751–0.6302) | 0.4860 (0.4354–0.5375) | 0.3526 (0.2993–0.4098) |
| DiffAugment epoch 30 | 0.4478 (0.3817–0.5229) | 0.5529 (0.4565–0.6226) | 0.2834 (0.2353–0.3361) |
| DiffAugment epoch 35 | 0.2980 (0.2358–0.3513) | 0.4395 (0.3783–0.4966) | 0.2833 (0.2340–0.3260) |
| DiffAugment epoch 40 | 0.3182 (0.2574–0.3759) | 0.4125 (0.3641–0.4597) | 0.2758 (0.2297–0.3351) |
| DiffAugment epoch 45 | 0.2691 (0.2011–0.3212) | 0.3843 (0.3319–0.4245) | 0.2342 (0.2008–0.2861) |
| DiffAugment epoch 50 | 0.2471 (0.2014–0.2915) | 0.4182 (0.3555–0.4724) | 0.2595 (0.2142–0.3144) |

At each five-epoch milestone the branch was evaluated before extension. Epoch 50 had lower full KID in every class than the baseline epoch 50. Epoch 45 scored better than epoch 50 for dog and wildlife, while epoch 50 scored better for cat. Subset ranges overlap and do not establish a statistically significant difference between those two. The complete metrics, original 512 PNGs per category per model, and class comparison grids are in `artifacts/checkpoints/phase31-evaluation/`. Selected 32-image before/after grids are `baseline-vs-diff-{cat,dog,wild}.png`.

## Diversity, category consistency and memorization

Mean within-class MobileNet feature cosine for baseline epoch 50 was 0.579/0.481/0.525 for cat/dog/wild. DiffAugment epoch 50 produced 0.582/0.488/0.529. These aggregate figures and the fixed grids show comparable variation in this sample, but cannot rule out mode collapse in other inputs. Blur, pixel-scale limitations and distorted faces remain.

A nearest-validation-feature category proxy agreed with the requested class on 483/413/468 of 512 baseline cat/dog/wild samples and 484/444/463 of 512 DiffAugment epoch-50 samples. The same proxy achieved 99.2%/98.4%/99.4% leave-one-out agreement on validation images. This is not an independent classifier benchmark and its feature and dataset biases matter. The wildlife decrease was 5 of 512 samples, while dog agreement increased by 31. Full confusion counts are in `category-proxy.json`.

Thirty-two fixed samples per class were compared to all 14,630 training images within class using cosine similarity in the same feature space. Maximum candidate similarities were 0.861 cat, 0.810 dog and 0.802 wildlife. Inspected top pairs shared pose and coloration with visible differences. Grids and all matches are in `nearest-diff50-*.png` and `neighbors.json`. This screen does not prove the absence of memorization.

## Selection and verification

DiffAugment epoch 50 was selected because its per-class KID improved over the active baseline, feature diversity was comparable, the category proxy showed improved dog agreement with small changes in the other classes, fixed-seed grids retained visible variety, and the limited nearest-neighbor screen showed no obvious direct copy in the inspected pairs. The two DiffAugment checkpoints 45 and 50 have close results, so the evidence does not establish that epoch 50 is universally superior.

The selected native archive is `artifacts/checkpoints/diffaugment-experiment/generator-050.keras`, SHA-256 `33fe90f21162c48047ceb72fed6691885165b3f7190f7a3347860b43a0fd342a`. It was atomically copied to the default `gan_generator.keras`. Independent CPU reload with `compile=False` matched pre-export references exactly. Its output was finite and in [−1, 1]. FastAPI returned PNG pixels identical to direct inference for fixed inputs, and a restarted API and React production build displayed the new checksum and generated an image. To roll back to the prior baseline, set `GAN_CHECKPOINT=artifacts/checkpoints/full-baseline/generator-050.keras` and restart the service. The pilot is a second rollback option.

The CPU regression tests, augmentation gradient tests, checkpoint retention test, React production build, API checks and a browser check passed. The frozen ImageNet model is used only for evaluation. FID was not computed. Native macOS and Windows inference have not been verified.
