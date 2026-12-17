import logging
import os
import csv
import json
import base64
import secrets
import threading
import time
import io
import zipfile
import binascii
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.app.inference.registry import ModelRegistry
from ml.gan.contract import DEFAULT_MODEL, ROOT


class GenerationRequest(BaseModel):
    class_name: str
    seed: int = Field(ge=0, le=2**32 - 1, strict=True)
    model_id: str | None = None
    domain: str | None = None


class BatchRequest(BaseModel):
    class_name: str
    model_id: str | None = None
    count: int = Field(default=1, ge=1, le=16, strict=True)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1, strict=True)
    domain: str | None = None


class InterpolationRequest(BaseModel):
    class_name: str
    model_id: str
    seed_a: int = Field(ge=0, le=2**32 - 1, strict=True)
    seed_b: int = Field(ge=0, le=2**32 - 1, strict=True)
    coefficients: list[float] = Field(min_length=1, max_length=16)


class ZipImage(BaseModel):
    filename: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9_.-]+\.png$")
    png_base64: str = Field(max_length=3_000_000)


class ZipRequest(BaseModel):
    images: list[ZipImage] = Field(min_length=1, max_length=16)


class ComparisonZipRequest(BaseModel):
    images: list[ZipImage] = Field(min_length=1, max_length=32)


inference_lock = threading.BoundedSemaphore(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.registry = ModelRegistry()
    try:
        app.state.registry.get(app.state.registry.default_id)
    except HTTPException:
        logging.getLogger(__name__).warning("Default generator unavailable")
    yield


app = FastAPI(title="NeuraCanvas AI", lifespan=lifespan, docs_url=None, redoc_url=None)


def current_generator():
    return app.state.registry.get(app.state.registry.default_id)[0]


def resolve_model_id(model_id: str | None, category: str) -> str:
    if model_id != "afhq-specialists":
        return model_id or app.state.registry.default_id
    matches = [record["id"] for record in app.state.registry.records.values()
               if record.get("family") == "afhq-specialists" and record.get("category") == category]
    if len(matches) != 1:
        raise HTTPException(422, "No verified specialist is registered for this category.")
    return matches[0]


def validate_domain(model_id: str, domain: str | None) -> str:
    if model_id not in app.state.registry.records:
        raise HTTPException(404, "Unknown model")
    actual = app.state.registry.records[model_id].get("domain", "animals")
    if domain is not None and domain != actual:
        raise HTTPException(422, "Requested domain does not match the selected model.")
    return actual


@app.get("/api/model")
def model_info():
    current_generator()
    return app.state.registry.metadata(app.state.registry.default_id)


@app.get("/api/models")
def list_models(include_internal: bool = False):
    return app.state.registry.list_models(include_internal=include_internal)


@app.get("/api/domains")
def list_domains():
    domains = {}
    for model in app.state.registry.list_models():
        domain = model.get("domain", "animals")
        entry = domains.setdefault(domain, {"id": domain, "classes": [], "model_ids": []})
        entry["model_ids"].append(model["id"])
        for name in model["classes"]:
            if name not in entry["classes"]: entry["classes"].append(name)
    return list(domains.values())


@app.get("/api/models/{model_id}")
def selected_model_info(model_id: str):
    return app.state.registry.metadata(model_id)


@app.post("/api/generate")
def generate(request: GenerationRequest):
    model_id = resolve_model_id(request.model_id, request.class_name)
    domain = validate_domain(model_id, request.domain)
    start = time.perf_counter()
    with inference_lock:
        generator, _ = app.state.registry.get(model_id)
        if request.class_name not in generator.contract.get("supported_classes", generator.contract["classes"]):
            raise HTTPException(422, "Choose a class supported by the installed generator.")
        image = generator.generate_png(request.class_name, request.seed)
    return Response(image, media_type="image/png",
                    headers={"Cache-Control": "no-store", "X-Model-SHA256": generator.sha256,
                             "X-Model-ID": model_id,
                             "X-Generation-Domain": domain,
                             "X-Model-Version": str(generator.training.get("epoch", generator.training.get("epochs", "unknown"))),
                             "X-Generation-Duration-Seconds": str(time.perf_counter() - start),
                             "X-Native-Resolution": f'{generator.contract["image_shape"][1]}x{generator.contract["image_shape"][0]}',
                             "X-Generation-Class": request.class_name, "X-Generation-Seed": str(request.seed)})


@app.post("/api/generate/batch")
def generate_batch(request: BatchRequest):
    model_id = resolve_model_id(request.model_id, request.class_name)
    domain = validate_domain(model_id, request.domain)
    base_seed = request.seed if request.seed is not None else secrets.randbits(32)
    seeds = [(base_seed + index) % (2**32) for index in range(request.count)]
    try:
        chunk_size = int(os.environ.get("INFERENCE_CHUNK_SIZE", "1"))
        if not 1 <= chunk_size <= 16:
            raise ValueError
    except ValueError:
        raise HTTPException(503, "INFERENCE_CHUNK_SIZE must be an integer between 1 and 16")
    start = time.perf_counter()
    with inference_lock:
        generator, _ = app.state.registry.get(model_id)
        if request.class_name not in generator.contract.get("supported_classes", generator.contract["classes"]):
            raise HTTPException(422, "Choose a class supported by the installed generator.")
        images = generator.generate_batch(request.class_name, seeds, chunk_size)
    duration = time.perf_counter() - start
    record = app.state.registry.records[model_id]
    name = generator.display_name if os.environ.get("GAN_CHECKPOINT") and model_id == app.state.registry.default_id else record["display_name"]
    return {"model_id": model_id, "model_name": name, "domain": domain,
            "model_version": generator.training.get("epoch", generator.training.get("epochs")),
            "sha256": generator.sha256, "training_epoch": generator.training.get("epoch", generator.training.get("epochs")),
            "category": request.class_name, "image_shape": generator.contract["image_shape"],
            "base_seed": base_seed, "seed_strategy": "(base_seed + index) modulo 2^32",
            "timestamp": datetime.now(timezone.utc).isoformat(), "duration_seconds": duration,
            "images": [{"seed": seed, "model_id": model_id, "sha256": generator.sha256, "domain": domain,
                        "model_version": generator.training.get("epoch", generator.training.get("epochs")),
                        "category": request.class_name, "image_shape": generator.contract["image_shape"],
                        "png_base64": base64.b64encode(image).decode("ascii")}
                       for seed, image in zip(seeds, images)]}


@app.post("/api/export/zip")
def export_zip(request: ZipRequest):
    return _export_zip(request.images)


@app.post("/api/interpolate")
def interpolate(request: InterpolationRequest):
    import math
    if any(not math.isfinite(t) or not 0 <= t <= 1 for t in request.coefficients):
        raise HTTPException(422, "Interpolation coefficients must be between 0 and 1.")
    model_id = resolve_model_id(request.model_id, request.class_name)
    domain = validate_domain(model_id, None)
    if domain != "animals":
        raise HTTPException(422, "Latent exploration is limited to animal models.")
    start = time.perf_counter()
    with inference_lock:
        generator, _ = app.state.registry.get(model_id)
        if generator.contract["latent_dim"] != 128 or request.class_name not in generator.contract.get("supported_classes", generator.contract["classes"]):
            raise HTTPException(422, "Choose a compatible 128-dimensional animal model and category.")
        latents = [generator.interpolate_latent(request.seed_a, request.seed_b, t) for t in request.coefficients]
        images = generator.generate_latents(request.class_name, latents)
    record = app.state.registry.records[model_id]
    name = generator.display_name if os.environ.get("GAN_CHECKPOINT") and model_id == app.state.registry.default_id else record["display_name"]
    return {"model_id": model_id, "model_name": name, "sha256": generator.sha256,
            "training_epoch": generator.training.get("epoch", generator.training.get("epochs")),
            "category": request.class_name, "seed_a": request.seed_a, "seed_b": request.seed_b,
            "latent_dim": generator.contract["latent_dim"], "method": "linear",
            "image_shape": generator.contract["image_shape"], "duration_seconds": time.perf_counter() - start,
            "frames": [{"coefficient": t, "png_base64": base64.b64encode(image).decode("ascii")}
                       for t, image in zip(request.coefficients, images)]}


@app.post("/api/export/comparison-zip")
def export_comparison_zip(request: ComparisonZipRequest):
    return _export_zip(request.images)


def _export_zip(images: list[ZipImage]):
    from PIL import Image, UnidentifiedImageError
    output = io.BytesIO()
    names = set()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for item in images:
            if item.filename in names:
                raise HTTPException(422, "Duplicate filenames")
            names.add(item.filename)
            try:
                data = base64.b64decode(item.png_base64, validate=True)
                with Image.open(io.BytesIO(data)) as image:
                    if image.format != "PNG" or image.width > 2048 or image.height > 2048:
                        raise ValueError("Invalid PNG")
                    image.verify()
            except (ValueError, binascii.Error, UnidentifiedImageError, OSError):
                raise HTTPException(422, "Invalid PNG")
            archive.writestr(item.filename, data)
    return Response(output.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="neuracanvas-images.zip"', "Cache-Control": "no-store"})


@app.get("/api/training/metrics")
def training_metrics():
    path = ROOT / "artifacts" / "checkpoints" / "full-baseline" / "metrics.csv"
    if not path.is_file():
        raise HTTPException(404, "Training metrics are unavailable.")
    with path.open(newline="") as file:
        return [
            {"epoch": int(row["epoch"]),
             "sample": f"/api/training/samples/{int(row['epoch'])}",
             **{key: float(value) for key, value in row.items() if key != "epoch"}}
            for row in csv.DictReader(file)
        ]


@app.get("/api/training/evaluation")
def training_evaluation():
    path = ROOT / "artifacts" / "checkpoints" / "full-baseline" / "phase3-evaluation" / "metrics.json"
    if not path.is_file():
        raise HTTPException(404, "Evaluation metrics are unavailable.")
    return json.loads(path.read_text())


@app.get("/api/training/checkpoints")
def training_checkpoints():
    run = ROOT / "artifacts" / "checkpoints" / "full-baseline"
    return [
        {"epoch": int(path.stem.split("-")[-1]), "artifact": path.name,
         "sample": f"/api/training/samples/{path.stem.split('-')[-1]}"}
        for path in sorted(run.glob("generator-[0-9][0-9][0-9].keras"))
    ]


@app.get("/api/training/samples/{epoch}")
def training_sample(epoch: int):
    if epoch < 1 or epoch > 999:
        raise HTTPException(404, "Sample unavailable.")
    path = ROOT / "artifacts" / "checkpoints" / "full-baseline" / "samples" / f"epoch-{epoch:03}.png"
    if not path.is_file():
        raise HTTPException(404, "Sample unavailable.")
    return Response(path.read_bytes(), media_type="image/png")


dist = Path(os.environ.get("NEURACANVAS_FRONTEND_DIST", ROOT / "frontend" / "dist")).expanduser().resolve()
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
