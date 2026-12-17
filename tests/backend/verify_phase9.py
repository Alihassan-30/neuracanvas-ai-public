"""Verify real CPU interpolation endpoints, metadata, and exports against staging."""
import base64
import io
import json
import os
import time
import zipfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw
from backend.app.inference.gan.runtime import Generator
from tests.backend.model_paths import model_path

BASE = os.environ.get("STUDIO_URL", "http://127.0.0.1:8007").rstrip("/")
OUT = Path("artifacts/generated/phase9")


def request(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    with urlopen(Request(BASE + path, data=data, headers={"Content-Type": "application/json"}), timeout=180) as response:
        return response.read()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    benchmarks = {}
    for category, epoch in (("cat", 25), ("dog", 20), ("wild", 15)):
        model_id = f"afhq-specialist-{category}-epoch-{epoch}"
        metadata = json.loads(request("/api/models/" + model_id))
        assert "model_path" not in metadata
        direct = Generator(model_path(model_id), "cpu")
        a, b = direct.seed_latent(42), direct.seed_latent(1000)
        np.testing.assert_array_equal(direct.interpolate_latent(42, 1000, .25), np.float32(.75)*a + np.float32(.25)*b)
        body = {"model_id": model_id, "class_name": category, "seed_a": 42, "seed_b": 1000}
        for count in (3, 8, 16):
            coefficients = [i/(count-1) for i in range(count)]
            start = time.perf_counter()
            result = json.loads(request("/api/interpolate", {**body, "coefficients": coefficients}))
            wall = time.perf_counter() - start
            assert result["sha256"] == direct.sha256 == metadata["sha256"]
            assert result["training_epoch"] == epoch and result["latent_dim"] == 128
            assert result["category"] == category and result["image_shape"] == [128, 128, 3]
            assert len(result["frames"]) == count
            images = [base64.b64decode(frame["png_base64"]) for frame in result["frames"]]
            assert images[0] == direct.generate_png(category, 42)
            assert images[-1] == direct.generate_png(category, 1000)
            assert images[0] == request('/api/generate', {'model_id': model_id, 'class_name': category, 'seed': 42})
            assert images[-1] == request('/api/generate', {'model_id': model_id, 'class_name': category, 'seed': 1000})
            assert images[count//2] == direct.generate_latents(category, [direct.interpolate_latent(42, 1000, coefficients[count//2])])[0]
            assert all(Image.open(io.BytesIO(data)).size == (128, 128) for data in images)
            repeat = json.loads(request("/api/interpolate", {**body, "coefficients": coefficients}))
            assert result["frames"] == repeat["frames"]
            benchmarks[f"{category}_{count}"] = {"wall_seconds": wall, "server_seconds": result["duration_seconds"]}
            if count == 8:
                folder = OUT / category
                folder.mkdir(exist_ok=True)
                grid = Image.new("RGB", (128*4, 148*2), "#151619")
                draw = ImageDraw.Draw(grid)
                for i, (data, coef) in enumerate(zip(images, coefficients)):
                    (folder / f"frame-{i+1:02}.png").write_bytes(data)
                    grid.paste(Image.open(io.BytesIO(data)), ((i%4)*128, (i//4)*148))
                    draw.text(((i%4)*128+3, (i//4)*148+130), f"t={coef:.3f}", fill="white")
                grid.save(OUT / f"{category}-sequence.png")
                (folder / "metadata.json").write_text(json.dumps({k:v for k,v in result.items() if k != "frames"} | {"coefficients": coefficients}, indent=2))
                zipped = request("/api/export/zip", {"images": [{"filename": f"frame-{i+1:02}.png", "png_base64": frame["png_base64"]} for i,frame in enumerate(result["frames"])]})
                with zipfile.ZipFile(io.BytesIO(zipped)) as archive:
                    assert [archive.read(name) for name in archive.namelist()] == images
        same = json.loads(request("/api/interpolate", {**body, "seed_b": 42, "coefficients": [0, .25, .5, 1]}))
        assert len({f["png_base64"] for f in same["frames"]}) == 1
        single = json.loads(request("/api/interpolate", {**body, "coefficients": [.5]}))
        benchmarks[f"{category}_single"] = single["duration_seconds"]
        print(category, "passed", flush=True)
    for extra in ({"seed_a": -1, "coefficients": [0]}, {"seed_a": 2**32, "coefficients": [0]}, {"seed_a": 1.5, "coefficients": [0]}, {"coefficients": [-.1]}, {"coefficients": [1.1]}, {"coefficients": []}, {"coefficients": [0]*17}, {"class_name":"dog", "coefficients":[0]}):
        try:
            request("/api/interpolate", {"model_id":"afhq-specialist-cat-epoch-25", "class_name":"cat", "seed_a":42, "seed_b":1000, **extra})
            raise AssertionError(f"Invalid request accepted: {extra}")
        except HTTPError as error:
            assert error.code == 422
    (OUT / "benchmarks.json").write_text(json.dumps(benchmarks, indent=2))
    print(json.dumps(benchmarks, indent=2))


if __name__ == "__main__":
    main()
