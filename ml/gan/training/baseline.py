"""Resumable full AFHQ baseline. Run from the repository root."""
import argparse
import csv
import json
import signal
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from ml.datasets.afhq import load_training_set
from ml.gan.contract import CLASSES, LATENT_DIM, ROOT, denormalize_pixels, export_generator
from ml.gan.models.conditional import build_discriminator, build_generator
from ml.gan.training.diffaugment import augment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'data/raw/afhq/train')
    parser.add_argument('--run', type=Path, default=ROOT / 'artifacts/checkpoints/full-baseline')
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--fork-checkpoint', type=Path)
    parser.add_argument('--discriminator-learning-rate', type=float, default=0.0002)
    parser.add_argument('--augment-flips', action='store_true')
    parser.add_argument('--diffaugment', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    if args.discriminator_learning_rate <= 0:
        parser.error('discriminator learning rate must be positive')
    if args.resume and args.fork_checkpoint:
        parser.error('choose either --resume or --fork-checkpoint')
    if args.diffaugment and args.augment_flips:
        parser.error('choose one augmentation policy')
    args.run.mkdir(parents=True, exist_ok=True)
    config = {'seed': 49, 'batch_size': 32, 'latent_dim': LATENT_DIM, 'classes': list(CLASSES), 'learning_rate': 0.0002, 'beta_1': 0.5, 'beta_2': 0.999, 'data': str(args.data.resolve())}
    if args.discriminator_learning_rate != 0.0002:
        config['discriminator_learning_rate'] = args.discriminator_learning_rate
    if args.augment_flips:
        config['augment_flips'] = True
    if args.diffaugment:
        config['diffaugment'] = {'brightness': 0.1, 'contrast': [0.9, 1.1], 'saturation': [0.9, 1.1], 'translation_pixels': 2, 'cutout_pixels': 7}
    if args.fork_checkpoint:
        config['fork_checkpoint'] = str(args.fork_checkpoint.resolve())
    config_path = args.run / 'config.json'
    if args.resume:
        existing = json.loads(config_path.read_text()) if config_path.exists() else {}
        if 'fork_checkpoint' in existing:
            config['fork_checkpoint'] = existing['fork_checkpoint']
        if existing != config:
            raise ValueError('Run configuration does not match')
    elif config_path.exists():
        raise FileExistsError('Run exists. Choose a new run directory or use --resume')
    else:
        config_path.write_text(json.dumps(config, indent=2))
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        raise RuntimeError('A CUDA GPU is required for this baseline')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    keras.utils.set_random_seed(49)
    generator, discriminator = build_generator(), build_discriminator()
    go = keras.optimizers.Adam(0.0002, beta_1=0.5, beta_2=0.999)
    do = keras.optimizers.Adam(0.0002, beta_1=0.5, beta_2=0.999)
    go.build(generator.trainable_variables)
    do.build(discriminator.trainable_variables)
    epoch = tf.Variable(0, dtype=tf.int64, trainable=False)
    rng = tf.random.Generator.from_seed(49)
    checkpoint = tf.train.Checkpoint(generator=generator, discriminator=discriminator, g_optimizer=go, d_optimizer=do, epoch=epoch, rng=rng)
    manager = tf.train.CheckpointManager(checkpoint, str(args.run / 'state'), max_to_keep=None)
    if args.resume:
        if not manager.latest_checkpoint:
            raise FileNotFoundError('No checkpoint to resume')
        checkpoint.restore(manager.latest_checkpoint).assert_existing_objects_matched()
    elif args.fork_checkpoint:
        source_config = args.fork_checkpoint.parent.parent / 'config.json'
        original = json.loads(source_config.read_text())
        expected = {k: v for k, v in config.items() if k not in ('fork_checkpoint', 'discriminator_learning_rate', 'augment_flips', 'diffaugment')}
        if original != expected:
            raise ValueError('Source checkpoint configuration does not match')
        checkpoint.restore(str(args.fork_checkpoint)).assert_existing_objects_matched()
        do.learning_rate.assign(args.discriminator_learning_rate)
    stop = False
    def interrupt(signum, frame):
        nonlocal stop
        stop = True
        print('Stopping after the current epoch', flush=True)
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    writer = tf.summary.create_file_writer(str(args.run / 'tensorboard'))
    metrics = args.run / 'metrics.csv'
    # A checkpoint is authoritative if a previous process stopped during an epoch.
    if args.resume and metrics.exists():
        with metrics.open(newline='') as f:
            rows = [r for r in csv.DictReader(f) if int(r['epoch']) <= int(epoch.numpy())]
        with metrics.open('w', newline='') as f:
            out = csv.DictWriter(f, fieldnames=['epoch', 'g_loss', 'd_loss', 'g_grad_norm', 'd_grad_norm', 'seconds'])
            out.writeheader(); out.writerows(rows)
    @tf.function
    def step(real, labels):
        noise = rng.normal((tf.shape(labels)[0], LATENT_DIM))
        with tf.GradientTape() as gt, tf.GradientTape() as dt:
            fake = generator([noise, labels], training=True)
            if args.diffaugment:
                real_input = augment(real, rng)
                fake_input = augment(fake, rng)
            elif args.augment_flips:
                real_mask = rng.uniform((tf.shape(labels)[0], 1, 1, 1)) < 0.5
                fake_mask = rng.uniform((tf.shape(labels)[0], 1, 1, 1)) < 0.5
                real_input = tf.where(real_mask, tf.reverse(real, axis=[2]), real)
                fake_input = tf.where(fake_mask, tf.reverse(fake, axis=[2]), fake)
            else:
                real_input, fake_input = real, fake
            real_score = discriminator([real_input, labels], training=True)
            fake_score = discriminator([fake_input, labels], training=True)
            dl = tf.reduce_mean(tf.nn.softplus(-real_score) + tf.nn.softplus(fake_score))
            gl = tf.reduce_mean(tf.nn.softplus(-fake_score))
        gg = gt.gradient(gl, generator.trainable_variables)
        dg = dt.gradient(dl, discriminator.trainable_variables)
        tf.debugging.check_numerics(gl, 'generator loss')
        tf.debugging.check_numerics(dl, 'discriminator loss')
        gn, dn = tf.linalg.global_norm(gg), tf.linalg.global_norm(dg)
        tf.debugging.check_numerics(gn, 'generator gradients')
        tf.debugging.check_numerics(dn, 'discriminator gradients')
        go.apply_gradients(zip(gg, generator.trainable_variables))
        do.apply_gradients(zip(dg, discriminator.trainable_variables))
        return gl, dl, gn, dn
    while int(epoch.numpy()) < args.epochs and not stop:
        number = int(epoch.numpy()) + 1
        data, count = load_training_set(args.data, 32, 49 + number)
        totals = np.zeros(4)
        start = time.monotonic()
        for real, labels in data:
            totals += np.array([float(v) for v in step(real, labels)]) * len(labels)
        values = totals / count
        duration = time.monotonic() - start
        fixed = np.random.default_rng(49).standard_normal((12, LATENT_DIM), dtype=np.float32)
        labels = np.repeat(np.arange(3, dtype=np.int32), 4).reshape(-1, 1)
        images = generator([fixed, labels], training=False).numpy()
        images = np.rint(denormalize_pixels(images)).clip(0, 255).astype(np.uint8)
        grid = np.concatenate([np.concatenate(images[i:i+4], axis=1) for i in (0, 4, 8)], axis=0)
        samples = args.run / 'samples'; samples.mkdir(exist_ok=True)
        tf.io.write_file(str(samples / f'epoch-{number:03}.png'), tf.io.encode_png(grid))
        originals = samples / f'epoch-{number:03}'
        originals.mkdir(exist_ok=True)
        for index, image in enumerate(images):
            tf.io.write_file(str(originals / f'{CLASSES[index // 4]}-{index % 4}.png'), tf.io.encode_png(image))
        row = [number, *values, duration]
        with metrics.open('a', newline='') as f:
            out = csv.writer(f)
            if f.tell() == 0: out.writerow(['epoch', 'g_loss', 'd_loss', 'g_grad_norm', 'd_grad_norm', 'seconds'])
            out.writerow(row)
        with writer.as_default():
            for name, value in zip(('g_loss', 'd_loss', 'g_grad_norm', 'd_grad_norm', 'seconds'), [*values, duration]):
                tf.summary.scalar(name, value, step=number)
        writer.flush()
        epoch.assign(number)
        print(f'Epoch {number}/{args.epochs}: G {values[0]:.4f}, D {values[1]:.4f}, {duration:.1f}s', flush=True)
        if number % 5 == 0 or stop or number == args.epochs:
            manager.save(checkpoint_number=number)
            export_generator(generator, args.run / f'generator-{number:03}.keras', {'epoch': number, 'config': config})
        if stop: break


if __name__ == '__main__':
    main()
