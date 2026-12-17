"""Inspect a completed Flowers checkpoint without modifying its training state."""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import keras
from ml.datasets.flowers import CLASSES
from ml.gan.models.highres import build_generator, build_discriminator


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    gpu = tf.config.list_physical_devices('GPU')
    if gpu: tf.config.experimental.set_memory_growth(gpu[0], True)
    g, ema, d = build_generator(5), build_generator(5), build_discriminator(5)
    tf.train.Checkpoint(generator=g, ema=ema, discriminator=d).restore(str(args.checkpoint)).expect_partial().assert_existing_objects_matched()
    manifest = json.loads(args.manifest.read_text())['manifest']['train']
    rows = [next(row for row in manifest if row['label'] == i) for i in range(5)]
    real = tf.stack([tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(str(args.data / row['path'])), channels=3), (128, 128), antialias=True) / 127.5 - 1 for row in rows])
    labels = tf.reshape(tf.range(5, dtype=tf.int32), (5, 1))
    rng = np.random.default_rng(6061)
    z = tf.constant(rng.standard_normal((5, 128), dtype=np.float32))
    shared = tf.repeat(z[:1], 5, axis=0)
    results = {}
    for name, model in [('raw', g), ('ema', ema)]:
        a = model([shared, labels], training=False).numpy()
        b = model([z, tf.zeros_like(labels)], training=False).numpy()
        results[name] = {'same_latent_different_labels_mean_abs': float(np.mean(np.abs(a[1:] - a[0]))),
                         'different_latents_same_label_mean_abs': float(np.mean(np.abs(b[1:] - b[0]))),
                         'output_min': float(a.min()), 'output_max': float(a.max())}
    fake = g([z, labels], training=False)
    results['discriminator'] = {'real_logits': d([real, labels], training=False).numpy().flatten().tolist(),
                                'fake_logits': d([fake, labels], training=False).numpy().flatten().tolist()}
    before = [v.numpy().copy() for v in g.trainable_variables]
    with tf.GradientTape() as tape:
        score = d([g([z, labels], training=True), labels], training=True)
        loss = tf.reduce_mean(tf.nn.softplus(-score))
    grads = tape.gradient(loss, g.trainable_variables)
    if any(x is None for x in grads): raise ValueError('missing generator gradient')
    norm = float(tf.linalg.global_norm(grads))
    if not np.isfinite(norm): raise ValueError('non-finite gradient')
    optimizer = keras.optimizers.Adam(.0002, beta_1=.5, beta_2=.999)
    optimizer.apply_gradients(zip(grads, g.trainable_variables))
    results['generator_update'] = {'gradient_norm': norm, 'changed_tensors': sum(not np.array_equal(a, v.numpy()) for a, v in zip(before, g.trainable_variables)), 'optimizer': 'fresh diagnostic Adam, in memory only'}
    results['train_class_counts'] = {name: sum(row['label'] == i for row in manifest) for i, name in enumerate(CLASSES)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__': main()
