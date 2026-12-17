"""Compare generated categories with held-out nearest features."""
import argparse
import json
from pathlib import Path

import keras
import numpy as np
from PIL import Image

from ml.gan.contract import CLASSES, ROOT
from ml.gan.evaluation.highres_compare import real_features
from ml.gan.evaluation.phase3 import features


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, required=True)
    args = parser.parse_args()
    extractor = keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False, pooling="avg", weights="imagenet")
    reference = np.concatenate([
        unit(real_features(extractor, sorted((ROOT / "data/raw/afhq/val" / name).glob("*.jpg"))))
        for name in CLASSES
    ])
    labels = np.repeat(np.arange(3), 500)
    report = {"method": "nearest validation feature cosine", "classes": list(CLASSES), "models": {}}
    similarities = reference @ reference.T
    np.fill_diagonal(similarities, -np.inf)
    predicted = labels[similarities.argmax(axis=1)]
    report["validation_leave_one_out"] = {
        name: float(np.mean(predicted[labels == i] == i)) for i, name in enumerate(CLASSES)
    }
    for model in ("baseline64", "candidate128"):
        report["models"][model] = {}
        for name in CLASSES:
            paths = sorted((args.evaluation / model / name).glob("*.png"))
            if len(paths) != 512:
                raise ValueError(f"Expected 512 samples in {model}/{name}")
            chunks = []
            for start in range(0, len(paths), 32):
                images = []
                for path in paths[start:start + 32]:
                    with Image.open(path) as image:
                        images.append(np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1)
                chunks.append(unit(features(extractor, np.stack(images))))
            predicted = labels[(np.concatenate(chunks) @ reference.T).argmax(axis=1)]
            report["models"][model][name] = {
                category: int(np.sum(predicted == i)) for i, category in enumerate(CLASSES)
            }
            print(model, name, report["models"][model][name], flush=True)
    (args.evaluation / "category-proxy.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
