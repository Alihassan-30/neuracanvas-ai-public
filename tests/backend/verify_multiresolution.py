"""Compare the running API with independently loaded archives on CPU."""
import io
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import keras
import tensorflow as tf
from PIL import Image, ImageDraw

try:
    import resource
except ImportError:  # Native Windows has no resource module.
    resource = None

import hashlib
from zipfile import ZipFile
from tests.backend.model_paths import model_path


BASE = os.environ.get("STUDIO_URL", "http://127.0.0.1:8000").rstrip("/")


def request(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        return response.read(), response.headers


def main():
    models = json.loads(request("/api/models")[0])
    samples = {}
    for entry in models:
        metadata = json.loads(request("/api/models/" + entry["id"])[0])
        start = time.perf_counter()
        assert "model_path" not in metadata
        path = model_path(entry["id"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with tf.device("/CPU:0"):
            direct = keras.models.load_model(path, compile=False)
        load = time.perf_counter() - start
        assert digest == metadata["sha256"]
        with ZipFile(path) as archive:
            contract = json.loads(archive.read("assets/neuracanvas.json"))["contract"]
        assert metadata["classes"] == contract.get("supported_classes", contract["classes"])
        assert metadata["latent_dim"] == 128 and metadata["output_range"] == [-1, 1]
        assert metadata["pixel_scale"] == 127.5 and metadata["color_mode"] == "RGB"
        assert tuple(direct.output_shape[1:]) == tuple(metadata["image_shape"])
        print(json.dumps({"model": entry["id"], "sha256": digest, "epoch": metadata["training_epoch"],
                          "shape": direct.output_shape, "latent_dim": metadata["latent_dim"],
                          "classes": metadata["classes"], "output_range": metadata["output_range"]}), flush=True)
        latencies = []
        for name in metadata["classes"]:
            for seed in (2, 42, 49, 100, 1000):
                payload = {"model_id": entry["id"], "class_name": name, "seed": seed}
                noise = np.random.default_rng(seed).standard_normal((1, metadata["latent_dim"]), dtype=np.float32)
                label = np.array([[contract["classes"].index(name)]], dtype=np.int32)
                with tf.device("/CPU:0"):
                    output = direct([noise, label], training=False).numpy()[0]
                assert np.isfinite(output).all() and output.min() >= -1.00001 and output.max() <= 1.00001
                expected = np.rint((output + 1) * metadata["pixel_scale"]).clip(0, 255).astype(np.uint8)
                start = time.perf_counter()
                actual, headers = request("/api/generate", payload)
                latencies.append(time.perf_counter() - start)
                repeated, _ = request("/api/generate", payload)
                with Image.open(io.BytesIO(actual)) as api:
                    assert api.mode == "RGB"
                    assert api.size == tuple(metadata["image_shape"][:2][::-1])
                    np.testing.assert_array_equal(np.asarray(api), expected)
                    samples[(entry["id"], name, seed)] = api.copy()
                assert actual == repeated and headers["X-Model-SHA256"] == digest
                assert headers["X-Model-ID"] == entry["id"] and headers["X-Generation-Class"] == name
                assert headers["X-Generation-Seed"] == str(seed)
        print(json.dumps({"model": entry["id"], "load_seconds": load,
                          "api_mean_seconds": sum(latencies) / len(latencies),
                          "api_max_seconds": max(latencies),
                          "verifier_peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None}), flush=True)
    output_dir = Path(__file__).resolve().parents[2] / "artifacts" / "generated" / "native-integration"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("cat", "dog", "wild"):
        grid = Image.new("RGB", (5 * 128, 2 * 152), "white")
        draw = ImageDraw.Draw(grid)
        shared = [entry for entry in models if set(entry["classes"]) == {"cat", "dog", "wild"}][:2]
        for row, entry in enumerate(shared):
            for col, seed in enumerate((2, 42, 49, 100, 1000)):
                image = samples[(entry["id"], name, seed)]
                x, y = col * 128, row * 152
                draw.text((x + 2, y + 2), f"{image.width}x{image.height} seed {seed}", fill="black")
                grid.paste(image, (x + (128 - image.width) // 2, y + 20 + (128 - image.height) // 2))
        grid.save(output_dir / f"{name}.png")
    print(f"Native-size comparison grids: {output_dir}", flush=True)
    for payload, expected in (({"model_id": "unknown", "class_name": "cat", "seed": 1}, 404),
                              ({"model_id": models[0]["id"], "class_name": "invalid", "seed": 1}, 422)):
        try:
            request("/api/generate", payload)
        except HTTPError as exc:
            assert exc.code == expected
        else:
            raise AssertionError("invalid request succeeded")


if __name__ == "__main__":
    main()
