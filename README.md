# NeuraCanvas AI

Originally developed by **Ali Hassan Tariq**. This public source edition was
exported from approved private-development commit `abdd947aaeda2f91c62f18727c2a0a7fb95df31a`.
It has independent Git history and excludes datasets, model checkpoints and
eleven historical screenshots containing generated animal images. See
[public edition notes](docs/PUBLIC_SOURCE_EDITION.md).

NeuraCanvas trains conditional GANs on AFHQ animal faces and generates native
64 × 64 and experimental 128 × 128 RGB images from a category and seed. One
checkout contains the trainer, the FastAPI inference service and the React
studio. The verified 64 × 64 DiffAugment epoch-50 model remains the default;
the R1 EMA epoch-45 model is an experimental option. Epochs 50, 55 and 60 of
the R1 experiment are available for internal comparison, not promoted releases.

| Environment | Role | Python 3.12 dependencies |
| --- | --- | --- |
| Ubuntu on WSL2, NVIDIA RTX 3070 Ti | Primary GAN training | `requirements/training-wsl2.txt` |
| MacBook Air M5, macOS ARM64 | Primary local demonstration | `backend/requirements.txt` for CPU |
| ThinkPad X1 Yoga, Windows x86-64 | Secondary local demonstration | `backend/requirements.txt` for CPU |

The Mac also has a separate opt-in Metal profile in `requirements/inference-macos-metal.txt`. Use its own virtual environment and set `MODEL_DEVICE=auto` to select a detected Apple GPU. The CPU profile is `requirements/inference-macos-cpu.txt`. Native macOS execution and Metal acceleration have not yet been tested on the target MacBook.

## Development entry points

Run Python modules from the repository root with the appropriate environment activated.

For a local CPU inference setup, create a Python 3.12 virtual environment and
install `backend/requirements.txt` with its Python interpreter. On Windows
PowerShell, for example:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
cd frontend
npm ci
npm run build
cd ..
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app
```

Install the required model archives described below before starting the service.
For WSL2 and macOS, create a separate virtual environment with `python3.12 -m
venv .venv` and use `.venv/bin/python` for installation and service commands.

- **Train** with `bash ml/gan/training/train-wsl2.sh`. The default dataset directory is `data/raw/afhq/train`, with subdirectories `cat`, `dog` and `wild`. The trainer accepts `--data`, `--epochs`, `--batch-size`, `--seed` and `--output`. [Training details](ml/README.md)
- **Serve** with `python -m uvicorn backend.app.main:app`. The default artifact is `artifacts/checkpoints/gan_generator.keras`. The API serves the built studio at `http://127.0.0.1:8000/`. [API and settings](backend/README.md)
- **Build the studio** with `npm ci` and `npm run build` in `frontend` before starting the API. The React bundle, styles and images all load locally. [Frontend development](frontend/README.md)
- **Verify the installed model** with `python -m ml.gan.evaluation.verify` in the inference environment. It checks every class against CPU predictions captured before export. The regression test, `python -m unittest discover -s tests/ml -v`, also exercises training and PNG encoding on a temporary fixture.

The Chrome DevTools browser regression scripts additionally need `websocket-client`;
install `requirements/testing.txt` in a test environment. Those scripts use local
Chrome and a separate staging backend. Model archives and datasets are external
to Git; `backend/app/model_registry.json` records the paths and SHA-256 hashes of
supported model archives. Place the matching archives at those repository-relative
paths before starting the application; the default model is required for the
default studio. Acquire archives from your own preserved trusted training output;
the repository does not provide an archive download service.

The studio supports model selection, native-resolution batches of 1–16 images,
automatic or manual seeds, deterministic regeneration, PNG/ZIP and JSON export,
bounded browser-local history, a gallery and training analytics. The model
archives travel separately from Git. With dependencies, the built studio and
archives installed, generation uses only the local machine. The interface and
batch behavior are documented in [Phase 4](docs/PHASE4.md),
[Phase 5](docs/PHASE5_UI_UX.md) and [Phase 5.1](docs/PHASE5_1_UI_POLISH.md).

The experimental animal specialists can also be compared with matched seeds.
Latent Explorer interpolates the input vectors of a selected specialist and
generates each frame with the GAN; it does not crossfade rendered images. Its
viewer supports zoom, fullscreen and downloads of the original PNGs. See the
[specialist integration](docs/PHASE7_1_INTEGRATION.md),
[Latent Explorer](docs/PHASE9_LATENT_SPACE_EXPLORER.md), and
[viewer refinement](docs/PHASE9_1_UI_REFINEMENT.md) reports. Experimental
models must be supplied separately and are not replacements for the default.

The generated images can still show painted texture, blur and malformed facial
details. No model has been selected solely on a KID score; improved visual
fidelity remains research work. Flowers experiments used a separate dataset;
their failed generator remains research-only and is not in the production registry.

Target-machine acceptance and platform-specific launch instructions are deployment milestones. [Architecture and verification scope](docs/ARCHITECTURE.md)
