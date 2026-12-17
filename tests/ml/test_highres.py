import tempfile
import unittest
from pathlib import Path

import keras
import numpy as np

from ml.gan.models.highres import build_discriminator, build_generator
from ml.gan.training.highres import export


class HighResolutionTest(unittest.TestCase):
    def test_generator_serialization_and_shapes(self):
        generator = build_generator()
        discriminator = build_discriminator()
        noise = np.random.default_rng(5).standard_normal((3, 128), dtype=np.float32)
        labels = np.arange(3, dtype=np.int32).reshape(-1, 1)
        expected = generator([noise, labels], training=False).numpy()
        self.assertEqual(expected.shape, (3, 128, 128, 3))
        self.assertEqual(discriminator([expected, labels], training=False).shape, (3, 1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generator.keras"
            export(generator, path, 1, {"seed": 49})
            loaded = keras.models.load_model(path, compile=False)
            actual = loaded([noise, labels], training=False).numpy()
        np.testing.assert_allclose(expected, actual, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
