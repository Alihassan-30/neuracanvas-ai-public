"""Explicit AFHQ-to-Flowers initialization; never copy animal embeddings."""
import hashlib
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from ml.gan.models.highres import build_generator, build_discriminator


def transfer(checkpoint, generator, discriminator):
    checkpoint = Path(checkpoint)
    files = [Path(str(checkpoint) + '.index'), Path(str(checkpoint) + '.data-00000-of-00001')]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    source_g, source_d = build_generator(), build_discriminator()
    status = tf.train.Checkpoint(generator=source_g, discriminator=source_d).restore(str(checkpoint))
    status.expect_partial().assert_existing_objects_matched()
    report = {'checkpoint': str(checkpoint.resolve()), 'source_sha256': hashes, 'transferred': [], 'fresh': []}

    def layers_of(model, cls):
        return [layer for layer in model.layers if isinstance(layer, cls)]

    def copy_layers(source, target, cls, group):
        a, b = layers_of(source, cls), layers_of(target, cls)
        if len(a) != len(b):
            raise ValueError(f'{group}: layer count mismatch')
        for i, (old, new) in enumerate(zip(a, b)):
            sw, tw = old.get_weights(), new.get_weights()
            if len(sw) != len(tw) or any(x.shape != y.shape for x, y in zip(sw, tw)):
                raise ValueError(f'{group}[{i}]: incompatible weights')
            new.set_weights(sw)
            if any(not np.array_equal(x, y) for x, y in zip(sw, new.get_weights())):
                raise AssertionError('transfer verification failed')
            report['transferred'].append({'layer': f'{group}[{i}]', 'shapes': [list(x.shape) for x in sw]})

    copy_layers(source_g, generator, keras.layers.Conv2D, 'generator.Conv2D')
    copy_layers(source_g, generator, keras.layers.BatchNormalization, 'generator.BatchNormalization')
    copy_layers(source_d, discriminator, keras.layers.Conv2D, 'discriminator.Conv2D')
    old = layers_of(source_g, keras.layers.Dense)[0].get_weights()[0]
    dense = layers_of(generator, keras.layers.Dense)[0]
    new = dense.get_weights()[0]
    if old.shape != new.shape or old.shape != (192, 4096):
        raise ValueError('generator latent projection shape mismatch')
    original_conditioning = new[128:].copy()
    new[:128] = old[:128]
    dense.set_weights([new])
    assert np.array_equal(dense.get_weights()[0][:128], old[:128])
    assert np.array_equal(dense.get_weights()[0][128:], original_conditioning)
    report['transferred'].append({'layer': 'generator.Dense[0] latent rows 0:128', 'shape': [128, 4096]})
    report['fresh'] = ['generator.Dense[0] conditioning rows 128:192', 'generator.class_embedding (5x64)',
                       'discriminator.class_embedding (5x128)', 'discriminator.Dense[0] feature head',
                       'discriminator.Dense[1] score head', 'both Adam optimizer states']
    return report
