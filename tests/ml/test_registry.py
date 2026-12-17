import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
import io

import numpy as np
import tensorflow as tf
from PIL import Image

from fastapi import HTTPException

from backend.app.inference.registry import ModelRegistry
from backend.app.inference.gan.runtime import Generator, validate_contract
from backend.app.inference.registry import public_contract, public_training_config


class RegistryTest(unittest.TestCase):
    def test_training_metadata_redacts_nested_machine_paths(self):
        config = {"data": "/home/user/data", "checkpoint": r"C:\Users\user\model.keras", "nested": ["/mnt/c/secret", "relative/data", 42]}
        self.assertEqual(public_training_config(config), {"data": "[local path redacted]", "checkpoint": "[local path redacted]", "nested": ["[local path redacted]", "relative/data", 42]})
    def test_contract_rejects_duplicate_categories_and_invalid_shapes(self):
        contract = {"classes": ["cat", "dog"], "latent_dim": 128, "image_shape": [128, 128, 3],
                    "architecture": "conditional", "color_mode": "RGB", "output_range": [-1, 1],
                    "pixel_scale": 127.5, "noise_distribution": "standard_normal"}
        validate_contract(contract)
        with self.assertRaises(ValueError):
            validate_contract({**contract, "classes": ["cat", "cat"]})
        with self.assertRaises(ValueError):
            validate_contract({**contract, "image_shape": [128, 128, 1]})
        validate_contract({**contract, "classes": ["flower"], "latent_dim": 5,
                           "image_shape": [16, 16, 1], "color_mode": "L",
                           "output_range": [0, 1], "pixel_scale": 255})

    def test_grayscale_batch_uses_dynamic_contract_and_chunking(self):
        generator = Generator.__new__(Generator)
        generator.device = "/CPU:0"
        generator.contract = {"classes": ["flower", "rose"], "latent_dim": 5,
                              "image_shape": [2, 2, 1], "color_mode": "L",
                              "output_range": [0, 1], "pixel_scale": 255}
        def fake_model(inputs, training):
            noise, labels = inputs
            assert noise.shape[1] == 5 and labels[0, 0] == 1 and training is False
            return tf.constant(np.full((len(noise), 2, 2, 1), 0.5, dtype=np.float32))
        generator.model = fake_model
        one = generator.generate_batch("rose", [3, 4], 1)
        chunks = generator.generate_batch("rose", [3, 4], 2)
        self.assertEqual(one, chunks)
        with Image.open(io.BytesIO(one[0])) as image:
            self.assertEqual((image.mode, image.size, image.getpixel((0, 0))), ("L", (2, 2), 128))

    def test_specialist_preserves_original_class_id_and_rejects_other_categories(self):
        generator = Generator.__new__(Generator)
        generator.device = "/CPU:0"
        generator.contract = {"classes": ["cat", "dog", "wild"], "supported_classes": ["dog"],
                              "latent_dim": 5, "image_shape": [2, 2, 3], "color_mode": "RGB",
                              "output_range": [-1, 1], "pixel_scale": 127.5}
        def fake_model(inputs, training):
            self.assertEqual(int(inputs[1][0, 0]), 1)
            return tf.zeros((1, 2, 2, 3))
        generator.model = fake_model
        self.assertTrue(generator.generate_png("dog", 42))
        self.assertEqual(public_contract(generator.contract)["classes"], ["dog"])
        with self.assertRaises(ValueError):
            generator.generate_png("cat", 42)

    def test_cache_evicts_least_recently_used_model(self):
        registry = ModelRegistry()
        registry.records = {name: {"path": name, "sha256": name} for name in ("one", "two", "three")}
        with patch("backend.app.inference.registry.Generator") as factory:
            factory.side_effect = lambda path, mode, **kwargs: type("Fake", (), {"sha256": path.name})()
            registry.get("one")
            registry.get("two")
            registry.get("one")
            registry.get("three")
        self.assertEqual(list(registry.cache), ["one", "three"])

    def test_loaded_identity_survives_file_replacement_and_unknown_id_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.keras"
            with ZipFile(path, "w") as archive:
                archive.writestr("assets/neuracanvas.json", json.dumps({"contract": {"classes": ["cat"]}}))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            record = {"id": "example", "path": str(path), "sha256": digest,
                      "display_name": "Example", "dataset": "test", "release_status": "experimental"}
            registry = ModelRegistry()
            registry.records = {"example": record}
            with patch("backend.app.inference.registry.Generator") as factory:
                model = factory.return_value
                model.sha256 = digest
                model.contract = {"classes": ["cat"]}
                model.training = {"epoch": 1}
                model.device = "/CPU:0"
                registry.get("example")
                path.write_bytes(b"replacement")
                self.assertEqual(registry.list_models()[0]["sha256"], digest)
                self.assertIs(registry.get("example")[0], model)
                factory.assert_called_once()
            with self.assertRaises(HTTPException) as error:
                registry.get("unknown")
            self.assertEqual(error.exception.status_code, 404)

    def test_checksum_mismatch_is_not_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.keras"
            path.write_bytes(b"wrong")
            registry = ModelRegistry()
            registry.records = {"example": {"path": str(path), "sha256": "expected"}}
            with patch("backend.app.inference.registry.Generator") as factory:
                factory.return_value.sha256 = "wrong"
                with self.assertRaises(HTTPException) as error:
                    registry.get("example")
            self.assertEqual(error.exception.status_code, 503)
            self.assertFalse(registry.cache)

    def test_checksum_is_checked_before_deserialization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.keras"
            path.write_bytes(b"untrusted bytes")
            registry = ModelRegistry()
            registry.records = {"example": {"path": str(path), "sha256": "0" * 64}}
            with patch("backend.app.inference.gan.runtime.keras.models.load_model") as load:
                with self.assertRaises(HTTPException) as error:
                    registry.get("example")
                self.assertEqual(error.exception.status_code, 503)
                load.assert_not_called()

    def test_corrupt_matching_archive_is_skipped_and_not_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.keras"
            path.write_bytes(b"not a zip archive")
            registry = ModelRegistry()
            registry.records = {"example": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                "display_name": "Example", "dataset": "test", "release_status": "experimental"}}
            self.assertEqual(registry.list_models(), [])
            with self.assertRaises(HTTPException) as error:
                registry.get("example")
            self.assertEqual(error.exception.status_code, 503)
            self.assertNotIn(str(path), str(error.exception.detail))


if __name__ == "__main__":
    unittest.main()
