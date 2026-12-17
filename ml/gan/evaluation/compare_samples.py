"""Compute simple pixel-space diversity and nearest-training-image comparisons."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ml.gan.contract import CLASSES, ROOT


def pixels(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB').resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255


def main():
    run = ROOT / 'artifacts/checkpoints/full-baseline'
    folders = sorted((run / 'samples').glob('epoch-*'))
    folders = [p for p in folders if p.is_dir()]
    if not folders:
        raise ValueError('No sample images found')
    output = run / 'evaluation'
    output.mkdir(exist_ok=True)
    report = {'epoch': folders[-1].name, 'metric': '32x32 RGB mean squared pixel distance', 'classes': {}}
    for name in CLASSES:
        samples = sorted(folders[-1].glob(f'{name}-*.png'))
        generated = np.stack([pixels(p) for p in samples])
        best = np.full(len(samples), np.inf)
        nearest = [None] * len(samples)
        for path in sorted((ROOT / 'data/raw/afhq/train' / name).glob('*')):
            if path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                continue
            candidate = pixels(path)
            distances = ((generated - candidate) ** 2).mean(axis=(1, 2, 3))
            for index in np.flatnonzero(distances < best):
                best[index] = distances[index]
                nearest[index] = path
        pairwise = [float(np.mean((generated[i] - generated[j]) ** 2)) for i in range(len(samples)) for j in range(i + 1, len(samples))]
        report['classes'][name] = {'mean_pairwise_mse': float(np.mean(pairwise)), 'nearest_mse': best.tolist(), 'nearest_files': [str(p.relative_to(ROOT)) for p in nearest]}
        grid = Image.new('RGB', (256, 128 * len(samples)), 'white')
        for index, (sample, original) in enumerate(zip(samples, nearest)):
            with Image.open(sample) as image:
                grid.paste(image.convert('RGB').resize((128, 128), Image.Resampling.NEAREST), (0, index * 128))
            with Image.open(original) as image:
                grid.paste(image.convert('RGB').resize((128, 128), Image.Resampling.BILINEAR), (128, index * 128))
        grid.save(output / f'{name}-nearest.png')
    (output / 'pixel-comparison.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
