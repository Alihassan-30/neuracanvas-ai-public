import json
import os
import threading
import hashlib
import logging
from io import BytesIO
from zipfile import ZipFile, BadZipFile
from collections import OrderedDict
from pathlib import Path, PureWindowsPath

from fastapi import HTTPException

from backend.app.inference.gan.runtime import ArtifactChecksumError, Generator, validate_contract
from ml.gan.contract import ROOT


def public_contract(contract):
    return {**contract, "classes": contract.get("supported_classes", contract["classes"])}


def public_training_config(value):
    """Redact absolute machine paths embedded in historical training metadata."""
    if isinstance(value, dict):
        return {key: public_training_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [public_training_config(item) for item in value]
    if isinstance(value, str) and (value.startswith("/") or PureWindowsPath(value).is_absolute()):
        return "[local path redacted]"
    return value


class ModelRegistry:
    def __init__(self):
        config_path = Path(os.environ.get("NEURACANVAS_MODEL_REGISTRY", Path(__file__).resolve().parents[1] / "model_registry.json"))
        records = json.loads(config_path.read_text(encoding="utf-8"))
        self.records = {item["id"]: item for item in records}
        if len(self.records) != len(records):
            raise ValueError("Duplicate model ID")
        self.default_id = "afhq-diffaugment-64"
        self.cache = OrderedDict()
        self.lock = threading.RLock()

    def get(self, model_id):
        if model_id not in self.records:
            raise HTTPException(404, "Unknown model")
        with self.lock:
            if model_id in self.cache:
                self.cache.move_to_end(model_id)
                return self.cache[model_id]
            record = self.records[model_id]
            override = os.environ.get("GAN_CHECKPOINT") if model_id == self.default_id else None
            path = (ROOT / Path(override or record["path"]).expanduser()).resolve()
            try:
                generator = Generator(path, os.environ.get("MODEL_DEVICE", "cpu"), expected_sha256=None if override else record["sha256"])
            except FileNotFoundError:
                raise HTTPException(503, "Model artifact is not installed")
            except ArtifactChecksumError:
                raise HTTPException(503, "Model artifact checksum differs from registry")
            except (OSError, ValueError, KeyError, TypeError, BadZipFile):
                logging.getLogger(__name__).warning("Unable to load configured model %s", model_id)
                raise HTTPException(503, "Model artifact is invalid or unavailable")
            if not override and generator.sha256 != record["sha256"]:
                raise HTTPException(503, "Model artifact checksum differs from registry")
            self.cache[model_id] = (generator, path)
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
            return generator, path

    def metadata(self, model_id):
        generator, path = self.get(model_id)
        record = self.records[model_id]
        name = generator.display_name if os.environ.get("GAN_CHECKPOINT") and model_id == self.default_id else record["display_name"]
        return {**public_contract(generator.contract), "id": model_id, "display_name": name,
                "model_name": name,
                "dataset": record["dataset"], "release_status": record["release_status"],
                "family": record.get("family"),
                "category": record.get("category"), "comparison_role": record.get("comparison_role"),
                "domain": record.get("domain", "animals"),
                "training_epoch": generator.training.get("epoch", generator.training.get("epochs")),
                "training_config": public_training_config(generator.training.get("config")), "sha256": generator.sha256,
                "artifact": path.name, "device": generator.device,
                "evaluation": self.evaluation(record, generator.sha256)}

    def evaluation(self, record, digest):
        path = ROOT / record.get("evaluation_path", "")
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        model = data.get("models", {}).get(record.get("evaluation_key"), {})
        if model.get("sha256") != digest:
            return None
        return {"protocol": data.get("extractor"), "generated_per_class": data.get("generated_per_class"),
                "validation_per_class": data.get("validation_per_class"), "classes": model.get("classes")}

    def list_models(self, include_internal=False):
        result = []
        for model_id, record in self.records.items():
            if record.get("release_status") == "internal" and not include_internal:
                continue
            with self.lock:
                if model_id in self.cache:
                    result.append(self.metadata(model_id))
                    continue
            override = os.environ.get("GAN_CHECKPOINT") if model_id == self.default_id else None
            path = (ROOT / Path(override or record["path"]).expanduser()).resolve()
            if not path.is_file():
                continue
            try:
                snapshot = path.read_bytes()
                digest = hashlib.sha256(snapshot).hexdigest()
                if not override and digest != record["sha256"]:
                    continue
                with ZipFile(BytesIO(snapshot)) as archive:
                    metadata = json.loads(archive.read("assets/neuracanvas.json"))
                contract = metadata["contract"]
                validate_contract(contract)
            except (OSError, ValueError, KeyError, TypeError, BadZipFile):
                logging.getLogger(__name__).warning("Skipping invalid configured model %s", model_id)
                continue
            training = metadata.get("training", {})
            if override:
                config = training.get("config") or {}
                name = "AFHQ DiffAugment" if config.get("diffaugment") else ("AFHQ pilot" if "epochs" in training else "AFHQ conditional GAN")
            else:
                name = record["display_name"]
            result.append({**public_contract(contract), "id": model_id, "display_name": name,
                           "dataset": record["dataset"], "release_status": record["release_status"],
                           "family": record.get("family"),
                           "category": record.get("category"), "comparison_role": record.get("comparison_role"),
                           "domain": record.get("domain", "animals"),
                           "training_epoch": training.get("epoch", training.get("epochs")), "sha256": digest,
                           "evaluation": self.evaluation(record, digest)})
        return result
