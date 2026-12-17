"""The shared input, label and pixel contract for the AFHQ generator."""

import json
import os
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "artifacts" / "checkpoints" / "gan_generator.keras"
CLASSES = ("cat", "dog", "wild")
LATENT_DIM = 128
IMAGE_SIZE = 64
IMAGE_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, 3)
PIXEL_SCALE = 127.5
METADATA_PATH = "assets/neuracanvas.json"
REFERENCE_PATH = "assets/cpu_reference.npy"


def model_contract():
    return {
        "version": 1,
        "architecture": "afhq_cgan_v1",
        "classes": list(CLASSES),
        "latent_dim": LATENT_DIM,
        "noise_distribution": "standard_normal",
        "image_shape": list(IMAGE_SHAPE),
        "color_mode": "RGB",
        "resize": "bilinear_antialias",
        "pixel_scale": PIXEL_SCALE,
        "output_range": [-1, 1],
    }


def normalize_pixels(pixels):
    return pixels / PIXEL_SCALE - 1.0


def denormalize_pixels(pixels):
    return (pixels + 1.0) * PIXEL_SCALE


def reference_inputs():
    noise = np.random.default_rng(42).standard_normal((len(CLASSES), LATENT_DIM), dtype=np.float32)
    labels = np.arange(len(CLASSES), dtype=np.int32).reshape(-1, 1)
    return [noise, labels]


def export_generator(generator, path: Path, training: dict):
    import tensorflow as tf

    if path.suffix != ".keras":
        raise ValueError("The generator export must use the .keras extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"contract": model_contract(), "training": training}
    # Capture the trained model before saving, using the demo device and all labels.
    with tf.device("/CPU:0"):
        reference = generator(reference_inputs(), training=False).numpy()
    buffer = BytesIO()
    np.save(buffer, reference, allow_pickle=False)
    # Publish weights and their label/pixel contract in one atomic replacement.
    with TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        generator.save(staged)
        with ZipFile(staged, "a") as archive:
            archive.writestr(METADATA_PATH, json.dumps(metadata, indent=2))
            archive.writestr(REFERENCE_PATH, buffer.getvalue(), compress_type=ZIP_DEFLATED)
        os.replace(staged, path)


def read_contract(path: Path):
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read(METADATA_PATH))
    if metadata.get("contract") != model_contract():
        raise ValueError("Generator metadata differs from the supported AFHQ contract")
    return metadata["contract"]
