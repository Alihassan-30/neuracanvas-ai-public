# Phase 4: batch generation

Phase 3.3 is `74ca694`; preview integration was preserved in `2f3edd7`.
The 64-pixel DiffAugment model remains the default; the 128-pixel epoch-45
model remains experimental. Epochs 50, 55 and 60 are available only when
`include_internal=true` is requested or “Show internal checkpoints” is enabled.
No model is promoted automatically and no training was performed.

## API and seeds

`POST /api/generate` remains backward-compatible and returns one PNG.
`POST /api/generate/batch` accepts `model_id` (optional), `class_name`,
`count` (integer 1–16) and optional `seed` (integer 0–4294967295). It returns
model ID, name, loaded checksum, epoch, category, native image shape, base seed,
UTC timestamp, duration and PNGs as base64; each image also has its individual
seed, model ID, checksum, category and shape. Missing seed uses a cryptographically
random 32-bit base seed. Image i uses `(base_seed + i) mod 2^32`, so extending
a manually seeded batch retains the same initial images and each can be
reproduced with the original model ID, checksum, category and individual seed.

`POST /api/export/zip` accepts `images`, an array of up to 16 objects with
`filename` and `png_base64`, validates PNG content and safe names, and returns a
lossless ZIP. `GET /api/models` excludes internal checkpoints;
`GET /api/models?include_internal=true` includes them when their archives are
present and match their registry digests. The cache holds at most two models.
Generation is serialized per process to bound concurrent model work.

`INFERENCE_CHUNK_SIZE` accepts 1–16 and defaults to 1. Each item is evaluated
individually within a chunk: tests showed TensorFlow's vectorized CPU operations
can change rounded PNG channels by one level compared with a single request.
This trades vectorized throughput for exact regeneration across batch sizes.
Contract validation supports arbitrary nonempty class mappings, latent sizes,
spatial sizes, RGB or single-channel `L`, and linear normalization ranges with
their matching `pixel_scale`; model input names/dtypes remain the shared
conditional-generator contract (`noise` and `class_id`).

The gallery holds at most 16 images. History persists only metadata, capped at
50 entries in browser local storage; it can be cleared. The studio can save
individual native PNGs, a ZIP, and JSON metadata. Regeneration verifies the
selected registry model checksum before accepting a result.

## Measurements

These are one local WSL CPU staging run with chunk size 4 and concurrent
browser tests; JSON sizes include base64. The first 128-pixel request included
a model reload. Results are indicative, not steady-state guarantees.

| Model | Images | Total seconds | Seconds/image | Response bytes |
|---|---:|---:|---:|---:|
| 64 | 1 | 0.055 | 0.055 | 11,428 |
| 64 | 2 | 0.051 | 0.025 | 24,133 |
| 64 | 4 | 0.081 | 0.020 | 44,958 |
| 64 | 8 | 0.155 | 0.019 | 88,286 |
| 64 | 16 | 0.260 | 0.016 | 180,694 |
| 128 | 1 | 0.189 | 0.189 | 39,928 |
| 128 | 2 | 0.072 | 0.036 | 77,660 |
| 128 | 4 | 0.110 | 0.028 | 155,250 |
| 128 | 8 | 0.201 | 0.025 | 297,510 |
| 128 | 16 | 0.373 | 0.023 | 590,665 |

Independent WSL CPU archive loads were 0.250 s (64) and 0.146 s (128); the
process peak resident memory was 619,052 KiB after the first and 631,416 KiB
after the second. This is not total system memory or a production peak.

## Verification

Twelve ML tests and the React production build passed. The batch integration
test exercised both public models at 1, 2, 4, 8 and 16 images, every category,
automatic and wrapping manual seeds, exact single-image regeneration, PNG/ZIP
contents, invalid requests and concurrent calls. It loaded and verified all
five archives and their metadata/checksums. Headless Chrome exercised the prior
single-image workflow, both resolutions, batch gallery, seed selection and
regeneration, internal model selection, previews, ZIP/JSON exports and history.
The Windows server was restarted and the batch and browser suites passed again
against the actual service on port 8000.

## macOS ARM64 preparation

Transfer the repository and the separately preserved model archives to the same
relative paths in `artifacts/checkpoints/`. Do not add weights to Git. With
Python 3.12, Node and npm installed, from the repository root:

```sh
python3.12 -m venv .venv-inference
source .venv-inference/bin/activate
python -m pip install -r requirements/inference-macos-cpu.txt
cd frontend && npm ci && npm run build && cd ..
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. After packages and artifacts are installed,
inference uses local models and does not require internet. For optional Metal,
use a separate environment with `requirements/inference-macos-metal.txt` and
set `MODEL_DEVICE=auto`; CPU remains the default. Neither configuration has
been executed on the target MacBook, so native macOS compatibility and Metal
acceleration are unverified.

## Files and limitations

Changes cover `backend/app/main.py`, `backend/app/inference/{registry.py,gan/runtime.py}`,
`backend/app/model_registry.json`, the studio TypeScript/CSS, batch and browser
verification scripts, registry tests, and the macOS CPU requirements file. No
weights or generated images are committed. History is local to one browser and
does not persist image bytes. Batch generation is deliberately not vectorized;
large future models may need lower chunk sizes. A GitHub account is authenticated,
but its token lacks `read:project`, so the Engineering Board could not be read or
updated without new permissions.
