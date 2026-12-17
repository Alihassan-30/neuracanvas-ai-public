"""Verify and benchmark a running batch API against both installed models."""
import base64
import io
import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

BASE = os.environ.get("STUDIO_URL", "http://127.0.0.1:8000").rstrip("/")


def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        return response.read()


def main():
    listed = json.loads(call("/api/models"))
    assert {"afhq-diffaugment-64", "afhq-r1-128"} <= {item["id"] for item in listed}
    internal = json.loads(call("/api/models?include_internal=true"))
    assert len(internal) >= 5
    for info in internal:
        loaded = json.loads(call("/api/models/" + info["id"]))
        assert loaded["sha256"] == info["sha256"] and loaded["image_shape"] == info["image_shape"]
        print("verified model", info["id"], loaded["training_epoch"], loaded["sha256"], flush=True)
    results = []
    for info in listed:
        model_id = info["id"]
        category = info["classes"][0]
        for count in (1, 2, 4, 8, 16):
            body = {"model_id": model_id, "class_name": category, "seed": 4294967294, "count": count}
            start = time.perf_counter()
            raw = call("/api/generate/batch", body)
            elapsed = time.perf_counter() - start
            result = json.loads(raw)
            assert result["sha256"] == info["sha256"] and len(result["images"]) == count
            assert [x["seed"] for x in result["images"]] == [(4294967294 + i) % 2**32 for i in range(count)]
            for item in result["images"]:
                decoded = base64.b64decode(item["png_base64"], validate=True)
                with Image.open(io.BytesIO(decoded)) as image:
                    assert image.size == tuple(info["image_shape"][:2][::-1]) and image.format == "PNG"
                single = call("/api/generate", {"model_id": model_id, "class_name": category, "seed": item["seed"]})
                assert single == decoded
            if count == 16:
                files = [{"filename": f"{model_id}-{category}-{i['seed']}.png", "png_base64": i["png_base64"]} for i in result["images"]]
                archive = call("/api/export/zip", {"images": files})
                with zipfile.ZipFile(io.BytesIO(archive)) as z:
                    assert z.namelist() == [f["filename"] for f in files]
                    assert all(z.read(f["filename"]) == base64.b64decode(f["png_base64"]) for f in files)
            results.append({"model": model_id, "count": count, "seconds": elapsed,
                            "per_image": elapsed/count, "response_bytes": len(raw)})
            print(json.dumps(results[-1]), flush=True)
        for category in info["classes"]:
            data = json.loads(call("/api/generate/batch", {"model_id": model_id, "class_name": category, "count": 2}))
            assert data["category"] == category and len({i["seed"] for i in data["images"]}) == 2
            assert data["timestamp"] and data["duration_seconds"] >= 0
        def same_request(_):
            return json.loads(call("/api/generate/batch", {"model_id": model_id, "class_name": info["classes"][0], "seed": 49, "count": 2}))["images"]
        with ThreadPoolExecutor(max_workers=2) as executor:
            a, b = executor.map(same_request, range(2))
            assert a == b
    for body in ({"class_name": "cat", "count": 0}, {"class_name": "cat", "count": 17},
                 {"class_name": "unknown", "count": 1}, {"class_name": "cat", "model_id": "invalid"},
                 {"class_name": "cat", "seed": -1}):
        try:
            call("/api/generate/batch", body)
        except HTTPError as exc:
            assert exc.code in (404, 422)
        else:
            raise AssertionError(f"Invalid request accepted: {body}")
    for images in ([], [{"filename": "../unsafe.png", "png_base64": "AA=="}],
                   [{"filename": "bad.png", "png_base64": "not-base64"}]):
        try:
            call("/api/export/zip", {"images": images})
        except HTTPError as exc:
            assert exc.code == 422
        else:
            raise AssertionError("Invalid ZIP input accepted")
    print("Batch, single-image reproduction, PNG, ZIP, automatic seeds and concurrency passed", flush=True)


if __name__ == "__main__":
    main()
