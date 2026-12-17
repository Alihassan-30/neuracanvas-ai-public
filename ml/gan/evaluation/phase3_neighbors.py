"""Compare generated samples with all training images in frozen feature space."""
import json
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import keras
import numpy as np
from PIL import Image, ImageDraw

from ml.gan.contract import CLASSES, ROOT
from ml.gan.evaluation.phase3 import OUT, features, file_features
from ml.gan.evaluation.highres_compare import real_features


def unit(features_array):
    return features_array / np.maximum(np.linalg.norm(features_array, axis=1, keepdims=True), 1e-12)


def extractor_fingerprint(extractor):
    """Identify the actual frozen weights, including their order and shape."""
    digest = hashlib.sha256()
    for weight in extractor.weights:
        array = np.asarray(weight.numpy())
        digest.update(str(array.shape).encode('ascii'))
        digest.update(array.dtype.str.encode('ascii'))
        digest.update(array.tobytes())
    return digest.hexdigest()


def training_fingerprint(paths, root, extractor_hash, protocol):
    """Bind a feature cache to every training file's path and actual bytes."""
    digest = hashlib.sha256()
    digest.update((extractor_hash + '\0' + protocol + '\0').encode('utf-8'))
    for path in paths:
        relative = path.relative_to(root).as_posix().encode('utf-8')
        digest.update(len(relative).to_bytes(8, 'big'))
        digest.update(relative)
        file_hash = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                file_hash.update(block)
        digest.update(file_hash.digest())
    return digest.hexdigest()


def training_features(extractor, paths, cache, root, protocol, extractor_hash, *, feature_fn=None, normalize=True):
    cache_protocol = f'{protocol};normalized={normalize}'
    fingerprint = training_fingerprint(paths, root, extractor_hash, cache_protocol)
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as saved:
                if str(saved['fingerprint'].item()) == fingerprint:
                    cached = saved['features']
                    if cached.ndim == 2 and len(cached) == len(paths) and np.isfinite(cached).all():
                        return cached
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass
    extract = feature_fn or (real_features if protocol == 'highres' else file_features)
    train = extract(extractor, paths)
    if normalize:
        train = unit(train)
    if train.ndim != 2 or len(train) != len(paths) or not np.isfinite(train).all():
        raise ValueError('Feature extractor returned invalid training features')
    if training_fingerprint(paths, root, extractor_hash, cache_protocol) != fingerprint:
        raise ValueError('Training files changed during feature extraction; cache was not written')
    cache.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache.parent, suffix='.npz', delete=False) as temp:
        temporary = Path(temp.name)
    try:
        np.savez_compressed(temporary, features=train, fingerprint=fingerprint)
        os.replace(temporary, cache)
    finally:
        temporary.unlink(missing_ok=True)
    return train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--highres-protocol', action='store_true',
                        help='Use the 128-then-96 real-image preprocessing used by highres_compare')
    args = parser.parse_args()
    output = args.output.resolve()
    extractor = keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False, pooling="avg", weights="imagenet")
    extractor_hash = extractor_fingerprint(extractor)
    models = json.loads((output / "metrics.json").read_text())["models"]
    report = {}
    for name in CLASSES:
        paths = sorted(p for p in (ROOT / "data/raw/afhq/train" / name).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        cache = OUT / f"training-{'highres-' if args.highres_protocol else ''}{name}-v2.npz"
        manifest = [str(path.relative_to(ROOT)) for path in paths]
        train = training_features(extractor, paths, cache, ROOT, 'highres' if args.highres_protocol else 'standard', extractor_hash)
        print(f"Training features {name}: {len(paths)}", flush=True)
        for model in models:
            samples = sorted((output / model / name).glob("*.png"))[:32]
            generated = []
            for path in samples:
                with Image.open(path) as image:
                    generated.append(np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1)
            encoded = unit(features(extractor, np.stack(generated)))
            similarity = encoded @ train.T
            indices = similarity.argmax(axis=1)
            scores = similarity[np.arange(len(indices)), indices]
            key = f"{model}/{name}"
            report[key] = {"max_cosine": float(scores.max()), "mean_cosine": float(scores.mean()), "pairs": [{"generated": str(samples[i].relative_to(ROOT)), "training": manifest[int(index)], "cosine": float(scores[i])} for i, index in enumerate(indices)]}
            top = np.argsort(scores)[-8:][::-1]
            grid = Image.new("RGB", (256, 8 * 144), "white")
            draw = ImageDraw.Draw(grid)
            for row, index in enumerate(top):
                draw.text((3, row * 144), f"cosine {scores[index]:.4f}", fill="black")
                with Image.open(samples[index]) as image:
                    grid.paste(image.convert("RGB").resize((128, 128), Image.Resampling.NEAREST), (0, row * 144 + 16))
                with Image.open(paths[indices[index]]) as image:
                    grid.paste(image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR), (128, row * 144 + 16))
            grid.save(output / f"nearest-{model}-{name}.png")
    (output / "neighbors.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
