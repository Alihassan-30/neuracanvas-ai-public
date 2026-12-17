"""Train on a local AFHQ training split and export the generator."""

import argparse
from pathlib import Path

import keras
import tensorflow as tf

from ml.datasets.afhq import load_training_set
from ml.gan.contract import LATENT_DIM, ROOT, export_generator
from ml.gan.models.conditional import build_discriminator, build_generator


def train(data_dir: Path, output: Path, *, epochs: int, batch_size: int, seed: int, device: str, overwrite: bool = False):
    if min(epochs, batch_size) < 1 or seed < 0:
        raise ValueError("Use positive epochs and batch size, and a nonnegative seed")
    if output.exists() and not overwrite:
        raise FileExistsError("Output already exists; choose a new path or explicitly pass --overwrite")
    if device == "gpu":
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            raise RuntimeError("GPU training requires TensorFlow to detect the WSL2 NVIDIA device")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        tf.config.set_visible_devices([], "GPU")
    keras.utils.set_random_seed(seed)
    batches, count = load_training_set(data_dir, batch_size, seed)
    with tf.device("/GPU:0" if device == "gpu" else "/CPU:0"):
        generator, discriminator = build_generator(), build_discriminator()
        g_optimizer = keras.optimizers.Adam(2e-4, beta_1=0.5)
        d_optimizer = keras.optimizers.Adam(2e-4, beta_1=0.5)

        @tf.function(reduce_retracing=True)
        def step(real, labels):
            noise = tf.random.normal((tf.shape(labels)[0], LATENT_DIM))
            with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
                fake = generator([noise, labels], training=True)
                real_logits = discriminator([real, labels], training=True)
                fake_logits = discriminator([fake, labels], training=True)
                d_loss = tf.reduce_mean(tf.nn.softplus(-real_logits) + tf.nn.softplus(fake_logits))
                g_loss = tf.reduce_mean(tf.nn.softplus(-fake_logits))
            g_vars, d_vars = generator.trainable_variables, discriminator.trainable_variables
            g_optimizer.apply_gradients(zip(g_tape.gradient(g_loss, g_vars), g_vars))
            d_optimizer.apply_gradients(zip(d_tape.gradient(d_loss, d_vars), d_vars))
            return g_loss, d_loss

        history = []
        for epoch in range(epochs):
            g_total = d_total = 0.0
            for real, labels in batches:
                g_loss, d_loss = step(real, labels)
                g_total += float(g_loss) * len(labels)
                d_total += float(d_loss) * len(labels)
            history.append({"g_loss": g_total / count, "d_loss": d_total / count})
            print(f"Epoch {epoch + 1}/{epochs}  G {g_total / count:.4f}  D {d_total / count:.4f}", flush=True)
    export_generator(generator, output, {
        "seed": seed, "batch_size": batch_size, "images": count, "epochs": epochs, "history": history,
    })
    print(f"Exported {output}", flush=True)
    return generator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "afhq" / "train")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "checkpoints" / "new-training" / "generator.keras")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing output archive")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=3070)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args()
    train(args.data, args.output, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, device=args.device, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
