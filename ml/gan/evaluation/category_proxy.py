"""Nearest-validation-feature category agreement as a limited proxy."""
import json
import argparse

import keras
import numpy as np
from PIL import Image

from ml.gan.contract import CLASSES, ROOT
from ml.gan.evaluation.phase3 import features, file_features


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+')
    args = parser.parse_args()
    output = ROOT / 'artifacts/checkpoints/phase31-evaluation'
    metrics = json.loads((output / 'metrics.json').read_text())
    extractor = keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False, pooling='avg', weights='imagenet')
    reference = []
    for name in CLASSES:
        paths = sorted((ROOT / 'data/raw/afhq/val' / name).glob('*.jpg'))
        reference.append(unit(file_features(extractor, paths)))
    reference = np.concatenate(reference)
    labels = np.repeat(np.arange(3), 500)
    reference_matrix = reference @ reference.T
    np.fill_diagonal(reference_matrix, -np.inf)
    inferred = labels[reference_matrix.argmax(axis=1)]
    report = {'method': 'nearest held-out MobileNetV2 feature by cosine similarity',
              'limitations': 'validation reference performance is leave-one-out; correlated ImageNet features and domain overlap limit interpretation',
              'validation_leave_one_out': {}, 'models': {}}
    existing = output / 'category-proxy.json'
    if existing.exists():
        report['models'] = json.loads(existing.read_text())['models']
    for index, name in enumerate(CLASSES):
        report['validation_leave_one_out'][name] = float(np.mean(inferred[labels == index] == index))
    for model in (args.models or metrics['models']):
        report['models'][model] = {}
        for label, name in enumerate(CLASSES):
            paths = sorted((output / model / name).glob('*.png'))
            if len(paths) != 512:
                raise ValueError(f'Expected 512 generated images in {model}/{name}')
            groups = []
            for start in range(0, len(paths), 32):
                images = []
                for path in paths[start:start+32]:
                    with Image.open(path) as image:
                        images.append(np.asarray(image.convert('RGB'), dtype=np.float32) / 127.5 - 1)
                groups.append(unit(features(extractor, np.stack(images))))
            inferred = labels[(np.concatenate(groups) @ reference.T).argmax(axis=1)]
            report['models'][model][name] = {target: int(np.sum(inferred == index)) for index, target in enumerate(CLASSES)}
            print(model, name, report['models'][model][name], flush=True)
    (output / 'category-proxy.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
