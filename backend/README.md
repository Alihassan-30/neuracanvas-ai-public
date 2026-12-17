# Local inference API

Install `backend/requirements.txt` for CPU inference. Run `python -m uvicorn backend.app.main:app` from the repository root; Uvicorn defaults to loopback binding. The default generator loads at startup, and selected generators load on demand into a two-entry cache. Restart after replacing an installed artifact to discard cached models. A missing generator produces HTTP 503 with an installation message.

| Endpoint | Result |
| --- | --- |
| `GET /api/model` | The installed generator's contract and selected inference device |
| `GET /api/training/metrics` | The full baseline's recorded epoch metrics, when present |
| `GET /api/training/checkpoints` | Available baseline exports with sample references |
| `GET /api/training/evaluation` | Frozen-feature evaluation results, when present |
| `GET /api/training/samples/{epoch}` | Recorded fixed-seed epoch grid |
| `GET /api/models`, `GET /api/models/{id}`, `GET /api/domains` | Installed model and domain metadata; model details omit absolute local paths |
| `POST /api/generate` | A native-size PNG for a JSON body such as `{"class_name":"cat","seed":42}`; size depends on the selected model |
| `POST /api/generate/batch` | Up to 16 native PNGs with reproducibility metadata |
| `POST /api/interpolate` | Up to 16 linearly interpolated latent-space frames and metadata |
| `POST /api/export/zip`, `POST /api/export/comparison-zip` | Validated PNG ZIP downloads |
| `GET /` | The local studio when `frontend/dist` exists at startup |

`GAN_CHECKPOINT` accepts a local file path. Relative paths resolve from the source root. `MODEL_DEVICE` defaults to `cpu`. The optional `auto` mode selects an available GPU on Apple silicon and otherwise selects CPU. Supply settings in the process environment. The `.env.example` file lists the defaults.
