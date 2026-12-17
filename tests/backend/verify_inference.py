"""Compare direct generator inference with the running local API."""
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import keras
import numpy as np
from PIL import Image, ImageDraw

from ml.gan.contract import CLASSES, LATENT_DIM, ROOT, denormalize_pixels

SEEDS = (2, 49, 100, 1000, 10000)
BASE = os.environ.get("STUDIO_URL", "http://127.0.0.1:8000").rstrip("/")


def main():
    model_path = ROOT / "artifacts/checkpoints/diffaugment-experiment/generator-050.keras"
    expected_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    info = json.load(urlopen(BASE + "/api/model"))
    assert info["sha256"] == expected_hash
    assert info["classes"] == list(CLASSES)
    assert info["training_epoch"] == 50 and info["latent_dim"] == LATENT_DIM
    assert info["image_shape"] == [64, 64, 3]
    model = keras.models.load_model(model_path, compile=False)
    grid = Image.new("RGB", (len(SEEDS) * 128, len(CLASSES) * 160), "white")
    draw = ImageDraw.Draw(grid)
    maximum_difference = 0
    for label, name in enumerate(CLASSES):
        for column, seed in enumerate(SEEDS):
            latent = np.random.default_rng(seed).standard_normal((1, LATENT_DIM), dtype=np.float32)
            labels = np.array([[label]], dtype=np.int32)
            output = model([latent, labels], training=False).numpy()[0]
            assert output.shape == (64, 64, 3) and np.isfinite(output).all()
            assert output.min() >= -1 and output.max() <= 1
            direct = np.rint(denormalize_pixels(output)).clip(0, 255).astype(np.uint8)
            request = Request(
                BASE + "/api/generate",
                data=json.dumps({"class_name": name, "seed": seed}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=30) as response:
                assert response.headers["X-Model-SHA256"] == expected_hash
                assert response.headers["X-Generation-Class"] == name
                assert response.headers["X-Generation-Seed"] == str(seed)
                assert response.headers["Cache-Control"] == "no-store"
                api = np.asarray(Image.open(io.BytesIO(response.read())).convert("RGB"))
            with urlopen(request, timeout=30) as response:
                repeated = np.asarray(Image.open(io.BytesIO(response.read())).convert("RGB"))
            np.testing.assert_array_equal(api, repeated)
            difference = int(np.max(np.abs(api.astype(np.int16) - direct.astype(np.int16))))
            maximum_difference = max(maximum_difference, difference)
            np.testing.assert_array_equal(api, direct)
            top = label * 160
            left = column * 128
            draw.text((left + 3, top + 2), f"{name} {seed}", fill="black")
            grid.paste(Image.fromarray(direct), (left, top + 22))
            grid.paste(Image.fromarray(api), (left + 64, top + 22))
            draw.text((left + 3, top + 90), "direct     API", fill="black")
    destination = ROOT / "artifacts/generated/deployment-direct-vs-api.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    grid.save(destination)
    print(f"All 15 direct/API outputs match exactly. Maximum channel difference {maximum_difference}.")
    print(f"Comparison grid: {destination}")


if __name__ == "__main__":
    main()
