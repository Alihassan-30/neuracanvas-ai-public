"""Compare native high-resolution generations with the deployed 64px baseline."""
import argparse
import hashlib
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from ml.gan.contract import CLASSES, LATENT_DIM, ROOT, denormalize_pixels, normalize_pixels
from ml.gan.evaluation.phase3 import features, generate, kernel_distance


def real_features(extractor, paths):
    batches = []
    for start in range(0, len(paths), 32):
        images = []
        for path in paths[start:start + 32]:
            image = tf.io.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
            image.set_shape((None, None, 3))
            image = tf.image.resize(image, (128, 128), method="bilinear", antialias=True)
            images.append(normalize_pixels(image))
        batches.append(features(extractor, tf.stack(images)))
    return np.concatenate(batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    if args.count < 32:
        parser.error("at least 32 generated samples per class are required")
    args.output.mkdir(parents=True, exist_ok=True)
    extractor = keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False, pooling="avg", weights="imagenet")
    noise = np.random.default_rng(32049).standard_normal((args.count, LATENT_DIM), dtype=np.float32)
    paths = {"baseline64": ROOT / "artifacts/checkpoints/diffaugment-experiment/generator-050.keras", "candidate128": args.candidate}
    models = {name: keras.models.load_model(path, compile=False) for name, path in paths.items()}
    report = {"extractor": "ImageNet MobileNetV2 1.0 96, global-average pooled",
              "real_preprocessing": "RGB, antialiased bilinear resize 128 then 96",
              "generated_preprocessing": "native outputs antialiased bilinear resize to 96",
              "warning": "KID uses MobileNet features and a different real preprocessing protocol from Phase 3.1",
              "generated_per_class": args.count, "validation_per_class": 500, "seed": 32049,
              "subset_sampling": "100 without-replacement subsets of 128; 2.5th and 97.5th percentiles are descriptive, not confidence intervals",
              "models": {}}
    for name, model in models.items():
        report["models"][name] = {"sha256": hashlib.sha256(paths[name].read_bytes()).hexdigest(),
                                   "native_shape": list(model.output_shape[1:]), "classes": {}}
    for label, category in enumerate(CLASSES):
        val = sorted((ROOT / "data/raw/afhq/val" / category).glob("*.jpg"))
        if len(val) != 500:
            raise ValueError(f"Expected 500 validation images for {category}")
        real = real_features(extractor, val)
        for name, model in models.items():
            generated = generate(model, noise, label)
            folder = args.output / name / category
            folder.mkdir(parents=True, exist_ok=True)
            for i, pixels in enumerate(generated):
                Image.fromarray(np.rint(denormalize_pixels(pixels)).clip(0, 255).astype(np.uint8)).save(folder / f"{i:03}.png")
            encoded = np.concatenate([features(extractor, generated[i:i+32]) for i in range(0, len(generated), 32)])
            normalized = encoded / np.maximum(np.linalg.norm(encoded, axis=1, keepdims=True), 1e-12)
            similarity = normalized @ normalized.T
            entry = {"kid": kernel_distance(real, encoded), "mean_pairwise_cosine": float(similarity[np.triu_indices(args.count, 1)].mean())}
            if args.count >= 128:
                rng = np.random.default_rng(8117 + label)
                estimates = []
                for _ in range(100):
                    real_indices = rng.choice(len(real), 128, replace=False)
                    generated_indices = rng.choice(len(encoded), 128, replace=False)
                    estimates.append(kernel_distance(real[real_indices], encoded[generated_indices]))
                entry["kid_subset_mean"] = float(np.mean(estimates))
                entry["kid_subset_std"] = float(np.std(estimates, ddof=1))
                entry["kid_subset_percentiles"] = np.percentile(estimates, (2.5, 97.5)).tolist()
            report["models"][name]["classes"][category] = entry
            print(category, name, entry, flush=True)
        grid = Image.new("RGB", (8 * 128, 8 * 128 + 48), "white")
        draw = ImageDraw.Draw(grid)
        for row, name in enumerate(("baseline64", "candidate128")):
            top = row * (4 * 128 + 24)
            draw.text((4, top + 4), name, fill="black")
            for i in range(32):
                with Image.open(args.output / name / category / f"{i:03}.png") as image:
                    offset = (128 - image.width) // 2
                    grid.paste(image, (i % 8 * 128 + offset, top + 24 + i // 8 * 128 + offset))
        grid.save(args.output / f"comparison-{category}.png")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
