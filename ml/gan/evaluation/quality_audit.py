"""Audit checkpoints, conditional gradients, and held-out discriminator scores."""
import json
import math
import argparse
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from ml.datasets.afhq import _decode
from ml.gan.contract import CLASSES, LATENT_DIM, ROOT, denormalize_pixels
from ml.gan.models.conditional import build_discriminator, build_generator

RUN = ROOT / 'artifacts/checkpoints/full-baseline'
OUT = RUN / 'quality-audit'


def restore(path):
    generator, discriminator = build_generator(), build_discriminator()
    go = keras.optimizers.Adam(0.0002, beta_1=0.5)
    do = keras.optimizers.Adam(0.0002, beta_1=0.5)
    go.build(generator.trainable_variables)
    do.build(discriminator.trainable_variables)
    epoch = tf.Variable(0, dtype=tf.int64, trainable=False)
    rng = tf.random.Generator.from_seed(49)
    checkpoint = tf.train.Checkpoint(generator=generator, discriminator=discriminator,
                                     g_optimizer=go, d_optimizer=do, epoch=epoch, rng=rng)
    checkpoint.restore(str(path)).assert_existing_objects_matched()
    return generator, discriminator, go, do, epoch


def scores(discriminator, split, name, label):
    files = sorted((ROOT / 'data/raw/afhq' / split / name).glob('*.jpg'))
    indices = np.random.default_rng(405).choice(len(files), 500, replace=False)
    values = []
    for start in range(0, len(indices), 32):
        images = [_decode(str(files[i]), tf.constant(label))[0] for i in indices[start:start+32]]
        labels = tf.fill((len(images), 1), tf.cast(label, tf.int32))
        values.extend(discriminator([tf.stack(images), labels], training=False).numpy().reshape(-1).tolist())
    values = np.asarray(values)
    return {'count': len(values), 'mean_logit': float(values.mean()), 'fraction_positive': float((values > 0).mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-samples', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    generator, discriminator = build_generator(), build_discriminator()
    report = {'generator_parameters': generator.count_params(), 'discriminator_parameters': discriminator.count_params(),
              'batches_per_epoch': math.ceil(14630 / 32), 'checkpoints': {}}
    for epoch, state in ((25, 'state-phase2'), (75, 'state-phase75'), (100, 'state')):
        g, d, go, do, count = restore(RUN / state / f'ckpt-{epoch}')
        report['checkpoints'][str(epoch)] = {
            'epoch': int(count.numpy()), 'generator_updates': int(go.iterations.numpy()),
            'discriminator_updates': int(do.iterations.numpy()), 'scores': {}}
        for index, name in enumerate(CLASSES):
            report['checkpoints'][str(epoch)]['scores'][name] = {
                split: scores(d, split, name, index) for split in ('train', 'val')}
            print(epoch, name, report['checkpoints'][str(epoch)]['scores'][name], flush=True)
        noise = tf.random.stateless_normal((8, LATENT_DIM), (9, 5))
        labels = tf.reshape(tf.range(8) % 3, (-1, 1))
        with tf.GradientTape(persistent=True) as tape:
            fake = g([noise, labels], training=True)
            logits = d([fake, labels], training=True)
            loss = tf.reduce_mean(tf.nn.softplus(-logits))
        grads = tape.gradient(loss, g.trainable_variables)
        report['checkpoints'][str(epoch)]['generator_gradient_norm'] = float(tf.linalg.global_norm(grads))
        report['checkpoints'][str(epoch)]['embedding_gradient_norm'] = float(tf.linalg.global_norm(tape.gradient(loss, g.get_layer('class_embedding').trainable_variables)))
        del tape
        batch_norm = next(layer for layer in g.layers if isinstance(layer, keras.layers.BatchNormalization))
        moving_before = batch_norm.moving_mean.numpy().copy()
        g([noise, labels], training=False)
        report['checkpoints'][str(epoch)]['inference_batchnorm_unchanged'] = bool(np.array_equal(moving_before, batch_norm.moving_mean.numpy()))
        real, _ = _decode(str(next((ROOT / 'data/raw/afhq/train/cat').glob('*.jpg'))), tf.constant(0))
        with tf.GradientTape(persistent=True) as tape:
            real_logit = d([tf.expand_dims(real, 0), tf.constant([[0]], dtype=tf.int32)], training=True)
            fake_logit = d([tf.stop_gradient(g([noise[:1], labels[:1]], training=False)), labels[:1]], training=True)
            d_loss = tf.reduce_mean(tf.nn.softplus(-real_logit) + tf.nn.softplus(fake_logit))
        report['checkpoints'][str(epoch)]['discriminator_gradient_norm'] = float(tf.linalg.global_norm(tape.gradient(d_loss, d.trainable_variables)))
        embedding = next(layer for layer in d.layers if isinstance(layer, keras.layers.Embedding))
        report['checkpoints'][str(epoch)]['discriminator_embedding_gradient_norm'] = float(tf.linalg.global_norm(tape.gradient(d_loss, embedding.trainable_variables)))
        del tape
    noise = np.random.default_rng(32049).standard_normal((32, LATENT_DIM), dtype=np.float32)
    if args.skip_samples:
        (OUT / 'audit.json').write_text(json.dumps(report, indent=2))
        return
    artifacts = [('pilot', ROOT / 'artifacts/checkpoints/pilot-12-epochs.keras')]
    artifacts += [(p.stem.split('-')[-1], p) for p in sorted(RUN.glob('generator-[0-9][0-9][0-9].keras'))]
    for name, path in artifacts:
        model = keras.models.load_model(path, compile=False)
        for label, category in enumerate(CLASSES):
            images = model([noise, np.full((32, 1), label, dtype=np.int32)], training=False).numpy()
            images = np.rint(denormalize_pixels(images)).clip(0, 255).astype(np.uint8)
            folder = OUT / name / category
            folder.mkdir(parents=True, exist_ok=True)
            for i, image in enumerate(images):
                Image.fromarray(image).save(folder / f'{i:03}.png')
            grid = Image.new('RGB', (512, 256))
            for i, image in enumerate(images):
                grid.paste(Image.fromarray(image), (i % 8 * 64, i // 8 * 64))
            grid.save(OUT / f'{name}-{category}.png')
        print('Samples', name, flush=True)
    (OUT / 'audit.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
