"""Exercise validation, path disclosure and concurrent requests on staging."""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = os.environ.get("STUDIO_URL", "http://127.0.0.1:8009").rstrip("/")


def request(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    with urlopen(Request(BASE + path, data=body, headers={"Content-Type": "application/json"}), timeout=120) as response:
        return response.read()


def rejected(path, data, status=422):
    try:
        request(path, data)
    except HTTPError as error:
        assert error.code == status, (path, data, error.code)
        assert b"Traceback" not in error.read()
    else:
        raise AssertionError((path, data))


def main():
    model = "afhq-specialist-cat-epoch-25"
    detail = json.loads(request("/api/models/" + model))
    assert "model_path" not in detail
    assert not any(key.endswith("_path") for key in detail)
    def check_paths(value):
        if isinstance(value, dict):
            for item in value.values(): check_paths(item)
        elif isinstance(value, list):
            for item in value: check_paths(item)
        elif isinstance(value, str):
            assert not (re.match(r"^[A-Za-z]:[\\/]", value) or value.startswith("/home/") or value.startswith("/mnt/"))
    for listed in json.loads(request("/api/models?include_internal=true")):
        check_paths(json.loads(request("/api/models/" + listed["id"])))
    for seed in (-1, 2**32, 1.5, True, "42"):
        rejected("/api/generate", {"model_id": model, "class_name": "cat", "seed": seed})
    for count in (0, 17, 1.5, True, "2"):
        rejected("/api/generate/batch", {"model_id": model, "class_name": "cat", "seed": 42, "count": count})
    rejected("/api/generate", {"model_id": model, "class_name": "dog", "seed": 42})
    rejected("/api/generate", {"model_id": "not-a-model", "class_name": "cat", "seed": 42}, 404)
    rejected("/api/export/zip", {"images": [{"filename": "../outside.png", "png_base64": "aGVsbG8="}]})
    rejected("/api/export/zip", {"images": [{"filename": "safe.png", "png_base64": "aGVsbG8="}]})
    body = {"model_id": model, "class_name": "cat", "seed": 42}
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(lambda _: request("/api/generate", body), range(8)))
    assert len(set(outputs)) == 1
    print("Path disclosure, strict seeds and counts, category, ZIP validation and concurrent repeatability passed")


if __name__ == "__main__":
    main()
