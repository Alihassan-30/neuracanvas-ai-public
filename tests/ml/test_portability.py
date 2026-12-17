import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tensorflow as tf
from PIL import Image

from backend.app.inference.gan.runtime import Generator
from ml.gan.contract import CLASSES, DEFAULT_MODEL, LATENT_DIM, denormalize_pixels
from ml.gan.evaluation.verify import verify
from ml.gan.training.train import train
from ml.gan.training import train as training_module


class PortabilityTest(unittest.TestCase):
    def test_default_training_output_is_not_live_model(self):
        with patch('sys.argv', ['train']), patch.object(training_module, 'train') as run:
            training_module.main()
        self.assertNotEqual(run.call_args.args[1], DEFAULT_MODEL)
        self.assertFalse(run.call_args.kwargs['overwrite'])

    def test_existing_training_output_is_preserved(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "generator.keras"
            output.write_bytes(b"preserved")
            with self.assertRaises(FileExistsError):
                train(Path(directory), output, epochs=1, batch_size=1, seed=1, device="cpu")
            self.assertEqual(output.read_bytes(), b"preserved")
    def test_trained_generator_round_trip_on_cpu(self):
        # A tiny local fixture exercises training, the actual exporter and the API loader.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, name in enumerate(CLASSES):
                folder = root / "images" / name
                folder.mkdir(parents=True)
                rng = np.random.default_rng(label)
                pixels = rng.integers(0, 256, (72, 80, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(folder / "sample.png")
            artifact = root / "export" / "generator.keras"
            original = train(root / "images", artifact, epochs=1, batch_size=3, seed=42, device="cpu")
            self.assertLess(verify(artifact), 1e-5)
            loaded = Generator(artifact)
            self.assertEqual(loaded.device, "/CPU:0")
            self.assertEqual(loaded.contract["classes"], list(CLASSES))
            for label, name in enumerate(CLASSES):
                noise = np.random.default_rng(19).standard_normal((1, LATENT_DIM), dtype=np.float32)
                inputs = [noise, np.array([[label]], dtype=np.int32)]
                with tf.device("/CPU:0"):
                    expected = original(inputs, training=False).numpy()
                    actual = loaded.model(inputs, training=False).numpy()
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
                with Image.open(io.BytesIO(loaded.generate_png(name, 19))) as image:
                    self.assertEqual((image.format, image.mode, image.size), ("PNG", "RGB", (64, 64)))
                    pixels = denormalize_pixels(actual[0]).round().clip(0, 255).astype(np.uint8)
                    np.testing.assert_array_equal(np.asarray(image), pixels)


if __name__ == "__main__":
    unittest.main()
