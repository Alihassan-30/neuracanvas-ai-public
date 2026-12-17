"""Train an isolated native 128x128 AFHQ experiment on WSL2."""
import argparse
import csv
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import keras
import numpy as np
import tensorflow as tf

from ml.datasets.afhq import _training_files
from ml.gan.contract import CLASSES, LATENT_DIM, ROOT, denormalize_pixels, normalize_pixels
from ml.gan.models.highres import build_discriminator, build_generator
from ml.gan.training.diffaugment import augment


def dataset(path, batch, seed):
    paths, labels = _training_files(path)
    def decode(file, label):
        image = tf.io.decode_image(tf.io.read_file(file), channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(image, (128, 128), method="bilinear", antialias=True)
        return normalize_pixels(image), tf.reshape(label, (1,))
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    return ds.shuffle(len(paths), seed=seed).map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE), len(paths)


def export(model, path, epoch, config):
    metadata = {"contract": {"version": 2, "architecture": model.name, "classes": list(CLASSES),
                             "latent_dim": LATENT_DIM, "noise_distribution": "standard_normal",
                             "image_shape": [128, 128, 3], "color_mode": "RGB",
                             "resize": "bilinear_antialias", "pixel_scale": 127.5, "output_range": [-1, 1]},
                "training": {"epoch": epoch, "config": config, "weights": "ema"}}
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        model.save(staged)
        with ZipFile(staged, "a") as archive:
            archive.writestr("assets/neuracanvas.json", json.dumps(metadata, indent=2))
        os.replace(staged, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/afhq/train")
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/checkpoints/highres-128")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--r1-gamma", type=float, default=0.0)
    parser.add_argument("--r1-every", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.r1_gamma < 0 or args.r1_every < 1:
        parser.error("epochs, batch size and R1 interval must be positive; R1 gamma must be nonnegative")
    args.run.mkdir(parents=True, exist_ok=True)
    config = {"architecture": "afhq_cgan_128_v1", "data": str(args.data.resolve()), "seed": 49,
              "batch_size": args.batch_size, "latent_dim": LATENT_DIM, "classes": list(CLASSES),
              "image_size": 128, "learning_rate": 0.0002, "beta_1": 0.5, "beta_2": 0.999,
              "ema_decay": 0.999, "upsampling": "bilinear", "diffaugment": True}
    if args.r1_gamma:
        config.update({"r1_gamma": args.r1_gamma, "r1_every": args.r1_every})
    config_path = args.run / "config.json"
    if args.resume:
        if not config_path.exists() or json.loads(config_path.read_text()) != config:
            raise ValueError("Training configuration differs from the existing run")
    else:
        if config_path.exists():
            raise FileExistsError("Run already exists")
        config_path.write_text(json.dumps(config, indent=2))
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("WSL2 CUDA GPU required")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    keras.utils.set_random_seed(49)
    generator, discriminator = build_generator(), build_discriminator()
    ema = build_generator()
    ema.set_weights(generator.get_weights())
    go = keras.optimizers.Adam(0.0002, beta_1=0.5, beta_2=0.999)
    do = keras.optimizers.Adam(0.0002, beta_1=0.5, beta_2=0.999)
    go.build(generator.trainable_variables)
    do.build(discriminator.trainable_variables)
    epoch = tf.Variable(0, dtype=tf.int64, trainable=False)
    rng = tf.random.Generator.from_seed(49)
    checkpoint = tf.train.Checkpoint(generator=generator, ema=ema, discriminator=discriminator,
                                     g_optimizer=go, d_optimizer=do, epoch=epoch, rng=rng)
    manager = tf.train.CheckpointManager(checkpoint, str(args.run / "state"), max_to_keep=None)
    if args.resume:
        if not manager.latest_checkpoint:
            raise FileNotFoundError("No checkpoint to resume")
        checkpoint.restore(manager.latest_checkpoint).assert_existing_objects_matched()
    stop = False
    def interrupt(signum, frame):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    metrics = args.run / "metrics.csv"
    if args.resume and metrics.exists():
        with metrics.open(newline="") as f:
            rows = [row for row in csv.DictReader(f) if int(row["epoch"]) <= int(epoch.numpy())]
        with metrics.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "g_loss", "d_loss", "g_grad_norm", "d_grad_norm", "seconds", "images_per_second", "tf_peak_mib", "gpu_used_mib"])
            writer.writeheader()
            writer.writerows(rows)
    @tf.function(reduce_retracing=True)
    def step(real, labels):
        noise = rng.normal((tf.shape(labels)[0], LATENT_DIM))
        with tf.GradientTape() as gt, tf.GradientTape() as dt:
            fake = generator([noise, labels], training=True)
            real_input = augment(real, rng)
            real_score = discriminator([real_input, labels], training=True)
            fake_score = discriminator([augment(fake, rng), labels], training=True)
            gl = tf.reduce_mean(tf.nn.softplus(-fake_score))
            dl = tf.reduce_mean(tf.nn.softplus(-real_score) + tf.nn.softplus(fake_score))
            if args.r1_gamma:
                def r1_penalty():
                    with tf.GradientTape() as tape:
                        tape.watch(real_input)
                        logits = discriminator([real_input, labels], training=True)
                        total = tf.reduce_sum(logits)
                    gradients = tape.gradient(total, real_input)
                    return 0.5 * args.r1_gamma * args.r1_every * tf.reduce_mean(tf.reduce_sum(tf.square(gradients), axis=(1, 2, 3)))
                dl += tf.cond(tf.equal(tf.math.floormod(do.iterations, args.r1_every), 0), r1_penalty, lambda: tf.constant(0.0))
        gg = gt.gradient(gl, generator.trainable_variables)
        dg = dt.gradient(dl, discriminator.trainable_variables)
        gn, dn = tf.linalg.global_norm(gg), tf.linalg.global_norm(dg)
        for name, value in (("generator loss", gl), ("discriminator loss", dl), ("generator gradient", gn), ("discriminator gradient", dn)):
            tf.debugging.check_numerics(value, name)
        go.apply_gradients(zip(gg, generator.trainable_variables))
        do.apply_gradients(zip(dg, discriminator.trainable_variables))
        for average, current in zip(ema.weights, generator.weights):
            average.assign(0.999 * average + 0.001 * current)
        return gl, dl, gn, dn
    while int(epoch.numpy()) < args.epochs and not stop:
        number = int(epoch.numpy()) + 1
        batches, count = dataset(args.data, args.batch_size, 49 + number)
        totals = np.zeros(4)
        start = time.monotonic()
        tf.config.experimental.reset_memory_stats("GPU:0")
        for real, labels in batches:
            totals += np.array([float(v) for v in step(real, labels)]) * len(labels)
        elapsed = time.monotonic() - start
        values = totals / count
        noise = np.random.default_rng(49).standard_normal((12, LATENT_DIM), dtype=np.float32)
        labels = np.repeat(np.arange(3, dtype=np.int32), 4).reshape(-1, 1)
        images = ema([noise, labels], training=False).numpy()
        images = np.rint(denormalize_pixels(images)).clip(0, 255).astype(np.uint8)
        folder = args.run / "samples"
        folder.mkdir(exist_ok=True)
        grid = np.concatenate([np.concatenate(images[i:i+4], axis=1) for i in (0, 4, 8)], axis=0)
        tf.io.write_file(str(folder / f"epoch-{number:03}.png"), tf.io.encode_png(grid))
        try:
            used = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            used = "unavailable"
        peak = tf.config.experimental.get_memory_info("GPU:0")["peak"] / (1024 * 1024)
        with metrics.open("a", newline="") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(["epoch", "g_loss", "d_loss", "g_grad_norm", "d_grad_norm", "seconds", "images_per_second", "tf_peak_mib", "gpu_used_mib"])
            writer.writerow([number, *values, elapsed, count / elapsed, peak, used])
        epoch.assign(number)
        print(f"Epoch {number}/{args.epochs} G {values[0]:.4f} D {values[1]:.4f}, {elapsed:.1f}s, {count/elapsed:.1f} images/s, peak {peak:.0f} MiB", flush=True)
        if number % 5 == 0 or stop or number == args.epochs:
            manager.save(checkpoint_number=number)
            export(ema, args.run / f"generator-ema-{number:03}.keras", number, config)


if __name__ == "__main__":
    main()
