from pathlib import Path
from functools import lru_cache

import tensorflow as tf

from ml.gan.contract import CLASSES, IMAGE_SIZE, normalize_pixels


def _decode(path, label):
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    pixels = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE), method="bilinear", antialias=True)
    return normalize_pixels(pixels), tf.reshape(label, (1,))


@lru_cache(maxsize=1)
def _training_files(root: Path):
    paths, labels = [], []
    for class_id, name in enumerate(CLASSES):
        files = sorted(p for p in (root / name).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.is_file())
        if not files:
            raise ValueError(f"Expected local training images in {root / name}")
        paths.extend(map(str, files))
        labels.extend([class_id] * len(files))
    return paths, labels


def load_training_set(root: Path, batch_size: int, seed: int):
    paths, labels = _training_files(root)
    data = tf.data.Dataset.from_tensor_slices((paths, labels))
    data = data.shuffle(len(paths), seed=seed).map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
    return data.batch(batch_size).prefetch(tf.data.AUTOTUNE), len(paths)
