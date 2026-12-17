"""Repeated-subset KID and feature diversity with 512 samples per class."""
import argparse
import hashlib
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from ml.gan.contract import CLASSES, LATENT_DIM, ROOT, denormalize_pixels
from ml.gan.evaluation.phase3 import features, file_features, generate, kernel_distance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True, help='Entries as name=local-model-path')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/checkpoints/phase31-evaluation')
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    extractor = keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False, pooling='avg', weights='imagenet')
    weights = Path.home() / '.keras/models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5'
    real = {}
    for name in CLASSES:
        paths = sorted((ROOT / 'data/raw/afhq/val' / name).glob('*.jpg'))
        if len(paths) != 500:
            raise ValueError(f'Expected 500 validation images for {name}, found {len(paths)}')
        real[name] = file_features(extractor, paths)
        print('Validation', name, len(paths), flush=True)
    noise = np.random.default_rng(32049).standard_normal((512, LATENT_DIM), dtype=np.float32)
    report = {'extractor': 'ImageNet MobileNetV2 1.0 96 no-top global average pooling',
              'extractor_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
              'generated_per_class': 512, 'validation_per_class': 500, 'latent_seed': 32049,
              'subsets': 100, 'subset_size': 128, 'subset_seed': 8117,
              'interval': '2.5 and 97.5 percentiles of repeated without-replacement subsets; descriptive, not a confidence interval',
              'models': {}}
    existing_path = output / 'metrics.json'
    if existing_path.exists():
        existing = json.loads(existing_path.read_text())
        if {k: v for k, v in existing.items() if k != 'models'} != {k: v for k, v in report.items() if k != 'models'}:
            raise ValueError('Existing evaluation uses a different protocol')
        report['models'] = existing['models']
    for item in args.models:
        name, model_path = item.split('=', 1)
        model_path = Path(model_path)
        model = keras.models.load_model(model_path, compile=False)
        entry = {'sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(), 'classes': {}}
        for label, category in enumerate(CLASSES):
            fake = generate(model, noise, label)
            folder = output / name / category
            folder.mkdir(parents=True, exist_ok=True)
            for i, pixels in enumerate(fake):
                rgb = np.rint(denormalize_pixels(pixels)).clip(0, 255).astype(np.uint8)
                Image.fromarray(rgb).save(folder / f'{i:03}.png')
            encoded = np.concatenate([features(extractor, fake[i:i+32]) for i in range(0, 512, 32)])
            normalized = encoded / np.maximum(np.linalg.norm(encoded, axis=1, keepdims=True), 1e-12)
            similarity = normalized @ normalized.T
            upper = similarity[np.triu_indices(512, 1)]
            subset_rng = np.random.default_rng(8117 + label)
            estimates = []
            for _ in range(100):
                r = subset_rng.choice(len(real[category]), 128, replace=False)
                f = subset_rng.choice(len(encoded), 128, replace=False)
                estimates.append(kernel_distance(real[category][r], encoded[f]))
            entry['classes'][category] = {
                'kid_full': kernel_distance(real[category], encoded),
                'kid_subset_mean': float(np.mean(estimates)),
                'kid_subset_std': float(np.std(estimates, ddof=1)),
                'kid_subset_percentiles': np.percentile(estimates, [2.5, 97.5]).tolist(),
                'mean_pairwise_cosine': float(upper.mean()), 'max_pairwise_cosine': float(upper.max())}
            print(name, category, entry['classes'][category], flush=True)
        report['models'][name] = entry
    (output / 'metrics.json').write_text(json.dumps(report, indent=2))
    for category in CLASSES:
        grid = Image.new('RGB', (512, len(report['models']) * 280), 'white')
        draw = ImageDraw.Draw(grid)
        for row, name in enumerate(report['models']):
            draw.text((3, row * 280 + 4), name, fill='black')
            for i in range(32):
                with Image.open(output / name / category / f'{i:03}.png') as image:
                    grid.paste(image, (i % 8 * 64, row * 280 + 24 + i // 8 * 64))
        grid.save(output / f'comparison-{category}.png')


if __name__ == '__main__':
    main()
