# Primary demonstration machine

The MacBook Air M5 targets native macOS ARM64 CPU inference with the shared generator archive, FastAPI service and built React studio. The separate Metal environment is optional. Offline launch, CPU acceptance and Metal testing on the MacBook are pending.

## CPU preparation for on-device verification

Use Python 3.12 and Node.js 22.12 or newer on the Mac. Transfer the repository
and each selected `.keras` model archive separately; model weights and AFHQ
data are not included in Git. Preserve the artifact paths and verify SHA-256
checksums against `backend/app/model_registry.json` using `shasum -a 256`.
Do not transfer the WSL virtual environment or CUDA libraries.

From the repository root on macOS:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/inference-macos-cpu.txt
cd frontend
npm ci
npm run build
cd ..
MODEL_DEVICE=cpu python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/`. Dependencies and artifacts must be installed
before disconnecting from the network. Run the project tests and generate,
regenerate and download images on the actual MacBook before declaring acceptance.
The optional Metal profile is separate and is not required for CPU inference.
