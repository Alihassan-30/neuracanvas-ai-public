"""Evaluate checkpoints with frozen ImageNet MobileNetV2 features."""
import argparse
import hashlib
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from ml.gan.contract import CLASSES, LATENT_DIM, ROOT, denormalize_pixels
from ml.datasets.afhq import _decode

RUN = ROOT / "artifacts/checkpoints/full-baseline"
OUT = RUN / "phase3-evaluation"
COUNT = 128


def features(model, images):
    images = tf.image.resize(tf.convert_to_tensor(images), (96, 96), method="bilinear", antialias=True)
    return model(images, training=False).numpy()


def kernel_distance(real, generated):
    # Unbiased polynomial-kernel MMD, KID on these MobileNetV2 features.
    n, m = len(real), len(generated)
    dim = real.shape[1]
    xx = (real @ real.T / dim + 1) ** 3
    yy = (generated @ generated.T / dim + 1) ** 3
    xy = (real @ generated.T / dim + 1) ** 3
    return float((xx.sum() - np.trace(xx)) / (n * (n - 1)) +
                 (yy.sum() - np.trace(yy)) / (m * (m - 1)) - 2 * xy.mean())


def file_features(model, paths):
    result = []
    for start in range(0, len(paths), 32):
        batch = []
        for path in paths[start:start + 32]:
            image, _ = _decode(str(path), tf.constant(0))
            batch.append(image)
        result.append(features(model, tf.stack(batch)))
    return np.concatenate(result)


def generate(model, noise, label):
    result = []
    for start in range(0, len(noise), 32):
        batch = noise[start:start + 32]
        labels = np.full((len(batch), 1), label, dtype=np.int32)
        result.append(model([batch, labels], training=False).numpy())
    return np.concatenate(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["pilot", "025", "050", "075", "100"])
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    extractor = keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False, pooling="avg", weights="imagenet")
    weightfile = Path.home() / ".keras/models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5"
    weight_hash = hashlib.sha256(weightfile.read_bytes()).hexdigest()
    real = {}
    for name in CLASSES:
        paths = sorted((ROOT / "data/raw/afhq/val" / name).glob("*.jpg"))
        real[name] = file_features(extractor, paths)
        print(f"Validation {name}: {len(paths)}", flush=True)
    fixed = np.random.default_rng(32049).standard_normal((COUNT, LATENT_DIM), dtype=np.float32)
    extra = np.random.default_rng(92049).standard_normal((32, LATENT_DIM), dtype=np.float32)
    report = {"extractor": "Keras ImageNet MobileNetV2 1.0 96 no-top, global-average pooled", "extractor_sha256": weight_hash, "feature_dimension": 1280, "fixed_seed": 32049, "additional_seed": 92049, "samples_per_class": COUNT, "validation_per_class": {k: len(v) for k, v in real.items()}, "kid": "unbiased cubic polynomial MMD on all samples, gamma=1/1280, coef0=1", "models": {}}
    for key in args.models:
        if key == "pilot":
            path = ROOT / "artifacts/checkpoints/pilot-12-epochs.keras"
        elif key == "experiment035":
            path = ROOT / "artifacts/checkpoints/discriminator-lr-experiment/generator-035.keras"
        elif key == "experiment040":
            path = ROOT / "artifacts/checkpoints/discriminator-lr-experiment/generator-040.keras"
        elif key == "flips035":
            path = ROOT / "artifacts/checkpoints/flip-augmentation-experiment/generator-035.keras"
        else:
            path = RUN / f"generator-{key}.keras"
        if not path.exists():
            continue
        model = keras.models.load_model(path, compile=False)
        result = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "classes": {}}
        encoded_by_class = []
        for label, name in enumerate(CLASSES):
            fake = generate(model, fixed, label)
            more = generate(model, extra, label)
            output = out / key / name
            output.mkdir(parents=True, exist_ok=True)
            for index, image in enumerate(np.concatenate([fake, more])):
                rgb = np.rint(denormalize_pixels(image)).clip(0, 255).astype(np.uint8)
                Image.fromarray(rgb).save(output / f"{index:03}.png")
            encoded = features(extractor, fake)
            norms = np.linalg.norm(encoded, axis=1, keepdims=True)
            normalized = encoded / np.maximum(norms, 1e-12)
            encoded_by_class.append(normalized)
            similarities = normalized @ normalized.T
            upper = similarities[np.triu_indices(COUNT, 1)]
            result["classes"][name] = {"kid": kernel_distance(real[name], encoded), "mean_pairwise_cosine": float(upper.mean()), "max_pairwise_cosine": float(upper.max())}
            print(f"{key} {name} KID {result['classes'][name]['kid']:.6f}", flush=True)
        same_noise = [np.sum(encoded_by_class[i] * encoded_by_class[j], axis=1)
                      for i in range(len(CLASSES)) for j in range(i + 1, len(CLASSES))]
        result["conditioning"] = {
            "mean_same_noise_cross_class_cosine": float(np.concatenate(same_noise).mean()),
            "mean_within_class_cosine": float(np.mean([result["classes"][name]["mean_pairwise_cosine"] for name in CLASSES])),
        }
        report["models"][key] = result
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    for name in CLASSES:
        keys = list(report["models"])
        grid = Image.new("RGB", (64 * 8, (64 * 4 + 24) * len(keys)), "white")
        draw = ImageDraw.Draw(grid)
        for row, key in enumerate(keys):
            top = row * (64 * 4 + 24)
            draw.text((4, top + 4), key, fill="black")
            for i in range(32):
                with Image.open(out / key / name / f"{i:03}.png") as image:
                    grid.paste(image, ((i % 8) * 64, top + 24 + (i // 8) * 64))
        grid.save(out / f"comparison-{name}.png")


if __name__ == "__main__":
    main()
