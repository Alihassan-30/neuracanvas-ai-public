"""Compare an installed generator with its pre-export CPU predictions."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tensorflow as tf

from backend.app.inference.gan.runtime import Generator
from ml.gan.contract import DEFAULT_MODEL, REFERENCE_PATH, reference_inputs


def verify(path: Path) -> float:
    with ZipFile(path) as archive:
        expected = np.load(BytesIO(archive.read(REFERENCE_PATH)), allow_pickle=False)
    generator = Generator(path, mode="cpu")
    with tf.device(generator.device):
        actual = generator.model(reference_inputs(), training=False).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5, equal_nan=False)
    return float(np.max(np.abs(actual - expected)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    print(f"CPU round trip passed. Maximum absolute error {verify(args.model):.8g}")
