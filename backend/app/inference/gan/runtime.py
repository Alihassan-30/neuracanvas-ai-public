import io
import hashlib
import platform
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import keras
import numpy as np
import tensorflow as tf
from PIL import Image

from ml.gan.contract import METADATA_PATH


def inference_device(mode: str):
    if mode == "cpu":
        return "/CPU:0"
    if mode != "auto":
        raise ValueError("MODEL_DEVICE must be cpu or auto")
    if platform.system() == "Darwin" and platform.machine() == "arm64" and tf.config.list_physical_devices("GPU"):
        return "/GPU:0"
    return "/CPU:0"


def validate_contract(contract):
    classes = contract.get("classes")
    latent_dim = contract.get("latent_dim")
    shape = contract.get("image_shape")
    supported = contract.get("supported_classes", classes)
    if (not isinstance(classes, list) or not classes
            or not all(isinstance(name, str) and name for name in classes)
            or len(set(classes)) != len(classes)
            or not isinstance(supported, list) or not supported
            or not all(isinstance(name, str) and name for name in supported)
            or len(set(supported)) != len(supported)
            or any(name not in classes for name in supported)
            or not isinstance(latent_dim, int) or latent_dim < 1
            or not isinstance(shape, list) or len(shape) != 3
            or not all(isinstance(size, int) and size > 0 for size in shape)
            or (shape[2], contract.get("color_mode")) not in ((3, "RGB"), (1, "L"))
            or not isinstance(contract.get("architecture"), str)
            or contract.get("noise_distribution") != "standard_normal"):
        raise ValueError("Invalid generator contract")
    value_range = contract.get("output_range")
    scale = contract.get("pixel_scale")
    if (not isinstance(value_range, list) or len(value_range) != 2
            or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in value_range)
            or value_range[0] >= value_range[1] or not isinstance(scale, (int, float))
            or not math.isclose(scale, 255 / (value_range[1] - value_range[0]), rel_tol=1e-6)):
        raise ValueError("Invalid output normalization")


class ArtifactChecksumError(ValueError):
    """The archive bytes do not match the configured model identity."""


class Generator:
    def __init__(self, path: Path, mode: str = "cpu", expected_sha256: str | None = None):
        self.device = inference_device(mode)
        # Hash and load exactly the same archive bytes even if the deployed file
        # is replaced while this process is starting.
        contents = path.read_bytes()
        self.sha256 = hashlib.sha256(contents).hexdigest()
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ArtifactChecksumError("Model artifact checksum differs from registry")
        with TemporaryDirectory() as directory:
            snapshot = Path(directory) / "generator.keras"
            snapshot.write_bytes(contents)
            with ZipFile(snapshot) as archive:
                metadata = json.loads(archive.read(METADATA_PATH))
            self.contract = metadata["contract"]
            self.training = metadata.get("training", {})
            with tf.device(self.device):
                self.model = keras.models.load_model(snapshot, compile=False)
        config = self.training.get("config") or {}
        if config.get("diffaugment"):
            self.display_name = "AFHQ DiffAugment"
        elif "epochs" in self.training:
            self.display_name = "AFHQ pilot"
        else:
            self.display_name = "AFHQ conditional GAN"
        latent_dim = self.contract["latent_dim"]
        shape = self.contract["image_shape"]
        validate_contract(self.contract)
        inputs = [(x.name, tuple(x.shape), x.dtype) for x in self.model.inputs]
        if (
            self.model.name != self.contract["architecture"]
            or inputs != [("noise", (None, latent_dim), "float32"), ("class_id", (None, 1), "int32")]
            or self.model.output_shape != (None, *shape)
        ):
            raise ValueError("Generator signature differs from its metadata")

    def generate_png(self, name: str, seed: int) -> bytes:
        return self.generate_batch(name, [seed], 1)[0]

    def generate_batch(self, name: str, seeds: list[int], chunk_size: int = 1) -> list[bytes]:
        noise = [self.seed_latent(seed) for seed in seeds]
        return self.generate_latents(name, noise, chunk_size)

    def seed_latent(self, seed: int):
        return np.random.default_rng(seed).standard_normal(self.contract["latent_dim"], dtype=np.float32)

    def interpolate_latent(self, seed_a: int, seed_b: int, coefficient: float):
        if not math.isfinite(coefficient) or not 0 <= coefficient <= 1:
            raise ValueError("Interpolation coefficient must be between 0 and 1")
        a, b = self.seed_latent(seed_a), self.seed_latent(seed_b)
        if coefficient == 0 or seed_a == seed_b:
            return a
        if coefficient == 1:
            return b
        return (np.float32(1 - coefficient) * a + np.float32(coefficient) * b).astype(np.float32)

    def generate_latents(self, name: str, latents: list, chunk_size: int = 1) -> list[bytes]:
        if name not in self.contract.get("supported_classes", self.contract["classes"]):
            raise ValueError("Category is not supported by this generator")
        if not 1 <= chunk_size <= 16:
            raise ValueError("chunk_size must be between 1 and 16")
        outputs = []
        for offset in range(0, len(latents), chunk_size):
            chunk = latents[offset:offset + chunk_size]
            noise = np.stack(chunk).astype(np.float32)
            if noise.shape != (len(chunk), self.contract["latent_dim"]) or not np.isfinite(noise).all():
                raise ValueError("Invalid latent vector")
            labels = np.full((len(chunk), 1), self.contract["classes"].index(name), dtype=np.int32)
            # TensorFlow CPU kernels can differ by one PNG level when the batch
            # dimension changes. Evaluate each item separately so regeneration is
            # pixel-identical regardless of request count or configured chunk.
            with tf.device(self.device):
                images = np.concatenate([self.model([noise[i:i+1], labels[i:i+1]], training=False).numpy()
                                         for i in range(len(chunk))], axis=0)
            if tuple(images.shape[1:]) != tuple(self.contract["image_shape"]) or not np.isfinite(images).all():
                raise ValueError("Generator returned invalid output")
            for image in images:
                pixels = np.rint((image - self.contract["output_range"][0]) * self.contract["pixel_scale"]).clip(0, 255).astype(np.uint8)
                if self.contract["color_mode"] == "L":
                    pixels = pixels[:, :, 0]
                output = io.BytesIO()
                Image.fromarray(pixels).save(output, format="PNG")
                outputs.append(output.getvalue())
        return outputs
