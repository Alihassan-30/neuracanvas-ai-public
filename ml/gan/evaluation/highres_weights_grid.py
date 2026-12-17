"""Compare the raw and EMA weights from one complete training checkpoint."""
import argparse
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from ml.gan.models.highres import build_generator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    args = parser.parse_args()
    raw = build_generator()
    restored = tf.train.Checkpoint(generator=raw).restore(str(args.run / "state" / f"ckpt-{args.epoch}"))
    restored.expect_partial().assert_existing_objects_matched()
    ema = keras.models.load_model(args.run / f"generator-ema-{args.epoch:03}.keras", compile=False)
    noise = np.random.default_rng(49).standard_normal((12, 128), dtype=np.float32)
    labels = np.repeat(np.arange(3, dtype=np.int32), 4).reshape(-1, 1)
    grid = Image.new("RGB", (4 * 128, 6 * 128 + 40), "white")
    draw = ImageDraw.Draw(grid)
    for half, (name, model) in enumerate((("Raw", raw), ("EMA", ema))):
        top = half * (3 * 128 + 20)
        draw.text((4, top + 3), name, fill="black")
        images = model([noise, labels], training=False).numpy()
        for i, image in enumerate(images):
            pixels = np.rint((image + 1) * 127.5).clip(0, 255).astype(np.uint8)
            grid.paste(Image.fromarray(pixels), (i % 4 * 128, top + 20 + i // 4 * 128))
    output = args.run / "samples" / f"raw-vs-ema-{args.epoch:03}.png"
    grid.save(output)
    print(output)


if __name__ == "__main__":
    main()
