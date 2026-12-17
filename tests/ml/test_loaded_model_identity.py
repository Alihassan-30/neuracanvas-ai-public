import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import keras
import numpy as np

from backend.app.inference.gan.runtime import Generator
from ml.gan.contract import LATENT_DIM, export_generator
from ml.gan.models.conditional import build_generator


class LoadedModelIdentityTest(unittest.TestCase):
    def test_hash_tracks_loaded_snapshot_if_deployment_file_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "active.keras"
            other = Path(directory) / "other.keras"
            keras.utils.set_random_seed(10)
            original = build_generator()
            export_generator(original, path, {"epoch": 1})
            keras.utils.set_random_seed(20)
            export_generator(build_generator(), other, {"epoch": 2})
            original_bytes = path.read_bytes()
            expected_hash = hashlib.sha256(original_bytes).hexdigest()
            inputs = [np.zeros((1, LATENT_DIM), dtype=np.float32), np.zeros((1, 1), dtype=np.int32)]
            expected = original(inputs, training=False).numpy()
            load_model = keras.models.load_model

            def replace_then_load(snapshot, **kwargs):
                path.write_bytes(other.read_bytes())
                return load_model(snapshot, **kwargs)

            with patch("backend.app.inference.gan.runtime.keras.models.load_model", side_effect=replace_then_load):
                loaded = Generator(path)

            self.assertEqual(loaded.sha256, expected_hash)
            self.assertEqual(loaded.training["epoch"], 1)
            self.assertNotEqual(hashlib.sha256(path.read_bytes()).hexdigest(), loaded.sha256)
            np.testing.assert_allclose(loaded.model(inputs, training=False).numpy(), expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
