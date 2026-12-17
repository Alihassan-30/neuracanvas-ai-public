"""Transfer must preserve fresh category conditioning and source tensors."""
import tempfile
import unittest
from pathlib import Path
import keras
import numpy as np
import tensorflow as tf
from ml.gan.models.highres import build_generator, build_discriminator
from ml.gan.models.flowers_transfer import transfer


class TransferTest(unittest.TestCase):
    def test_compatible_weights_and_new_conditioning(self):
        sg, sd = build_generator(), build_discriminator()
        tg, td = build_generator(5), build_discriminator(5)
        before_g = tg.get_layer('class_embedding').get_weights()[0].copy()
        embedding = next(x for x in td.layers if isinstance(x, keras.layers.Embedding))
        before_d = embedding.get_weights()[0].copy()
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = tf.train.Checkpoint(generator=sg, discriminator=sd).save(str(Path(tmp) / 'source'))
            report = transfer(checkpoint, tg, td)
        np.testing.assert_array_equal(before_g, tg.get_layer('class_embedding').get_weights()[0])
        np.testing.assert_array_equal(before_d, embedding.get_weights()[0])
        source_convs = [x for x in sg.layers if isinstance(x, keras.layers.Conv2D)]
        target_convs = [x for x in tg.layers if isinstance(x, keras.layers.Conv2D)]
        for a, b in zip(source_convs, target_convs):
            for x, y in zip(a.get_weights(), b.get_weights()): np.testing.assert_array_equal(x, y)
        self.assertEqual(len(report['transferred']), 17)
        self.assertEqual(tg.output_shape, (None, 128, 128, 3))


if __name__ == '__main__': unittest.main()
