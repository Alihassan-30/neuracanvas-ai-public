import unittest

import numpy as np
import tensorflow as tf
from ml.gan.training.diffaugment import augment


class FlipGradientTest(unittest.TestCase):
    def test_diffaugment_is_reproducible_and_differentiable(self):
        images = tf.Variable(tf.ones((2, 64, 64, 3), dtype=tf.float32) * 0.2)
        with tf.GradientTape() as tape:
            result = augment(images, tf.random.Generator.from_seed(49))
            loss = tf.reduce_sum(result)
        gradient = tape.gradient(loss, images)
        again = augment(images, tf.random.Generator.from_seed(49))
        np.testing.assert_allclose(result.numpy(), again.numpy())
        self.assertEqual(tuple(result.shape), (2, 64, 64, 3))
        self.assertTrue(np.isfinite(gradient.numpy()).all())
        self.assertGreater(float(tf.linalg.global_norm([gradient])), 0)

    def test_flip_selection_preserves_gradient_to_generated_pixels(self):
        pixels = tf.Variable(tf.reshape(tf.range(24, dtype=tf.float32), (2, 2, 2, 3)))
        mask = tf.constant([True, False])[:, None, None, None]
        with tf.GradientTape() as tape:
            augmented = tf.where(mask, tf.reverse(pixels, axis=[2]), pixels)
            loss = tf.reduce_sum(augmented)
        gradient = tape.gradient(loss, pixels)
        np.testing.assert_array_equal(gradient.numpy(), np.ones((2, 2, 2, 3)))
        np.testing.assert_array_equal(augmented.numpy()[0], pixels.numpy()[0, :, ::-1])
        np.testing.assert_array_equal(augmented.numpy()[1], pixels.numpy()[1])


if __name__ == "__main__":
    unittest.main()
