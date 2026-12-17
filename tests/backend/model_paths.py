"""Resolve local test artifacts without disclosing host paths through the API."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def model_path(model_id):
    records = json.loads((ROOT / "backend/app/model_registry.json").read_text(encoding="utf-8"))
    record = next(item for item in records if item["id"] == model_id)
    override = os.environ.get("GAN_CHECKPOINT") if model_id == "afhq-diffaugment-64" else None
    return (ROOT / Path(override or record["path"]).expanduser()).resolve()
