# GAN training

Install `requirements/training-wsl2.txt` into a dedicated Python 3.12 environment. From the repository root, the WSL2 entry point is

```sh
bash ml/gan/training/train-wsl2.sh --data data/raw/afhq/train --epochs 10
```

The wrapper exposes the active environment's CUDA libraries to TensorFlow. Training checks for a GPU at startup. For a CPU smoke run, use `python -m ml.gan.training.train --device cpu` with the same dataset options.

The data loader reads local JPEG and PNG files, converts them to RGB, resizes with antialiased bilinear interpolation and scales the pixels to [−1, 1]. The shared contract sets the label order to cat, dog, wild. The generator combines 128 standard-normal latent values with a learned class embedding. Three upsampling and convolution blocks produce a 64 × 64 RGB image with a tanh output. The discriminator combines a learned image score and a class projection. Both networks train with Adam and non-saturating logistic losses.

The final export contains the generator graph and weights, class order, latent and pixel conventions, seed, batch size, example count and epoch losses. The default output is `artifacts/checkpoints/new-training/generator.keras`, separate from the live studio model. Existing output is rejected before training; choose another `--output` for each experiment, or use `--overwrite` only when an intentional replacement is needed. The discriminator and optimizers live in the training process.
