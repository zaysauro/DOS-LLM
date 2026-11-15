"""Local model registry and safe checkpoint management."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from dosllm.model import ByteTransformer, ModelConfig


def data_dir() -> Path:
    override = os.environ.get("DOSLLM_HOME")
    return Path(override).expanduser() if override else Path.home() / ".dosllm"


def registry_path() -> Path:
    return data_dir() / "registry.json"


def _read() -> dict[str, Any]:
    path = registry_path()
    if not path.exists():
        return {"schema_version": 1, "models": []}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read model registry at {path}: {exc}") from exc
    if value.get("schema_version") != 1 or not isinstance(value.get("models"), list):
        raise RuntimeError(f"Unsupported or invalid model registry: {path}")
    return value


def _write(value: dict[str, Any]) -> None:
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def list_models() -> list[dict[str, Any]]:
    return _read()["models"]


def get_model(model_id: str) -> dict[str, Any]:
    for item in list_models():
        if item["id"] == model_id:
            return item
    raise KeyError(f"Model not found: {model_id}")


def import_checkpoint(source: Path, model_id: str | None = None, name: str | None = None) -> dict[str, Any]:
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "config" not in checkpoint or "model" not in checkpoint:
        raise ValueError("Not a DOS-LLM checkpoint: expected config and model fields.")
    config = ModelConfig(**checkpoint["config"])
    model = ByteTransformer(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    model_id = (model_id or source.stem).strip().lower().replace(" ", "-")
    if not model_id or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in model_id):
        raise ValueError("Model ID may contain only lowercase letters, digits, '-' and '_'.")
    items = _read()
    if any(item["id"] == model_id for item in items["models"]):
        raise ValueError(f"Model ID already installed: {model_id}")
    target_dir = data_dir() / "models" / model_id
    target_dir.mkdir(parents=True, exist_ok=False)
    target = target_dir / "checkpoint.pt"
    target.write_bytes(source.read_bytes())
    record = {
        "id": model_id,
        "name": name or checkpoint.get("profile") or model_id,
        "version": "local",
        "format": "pytorch-checkpoint",
        "path": str(target),
        "config": config.to_dict(),
        "size_bytes": target.stat().st_size,
        "installed_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
    }
    items["models"].append(record)
    _write(items)
    return record


def remove_model(model_id: str) -> None:
    import shutil

    items = _read()
    matches = [item for item in items["models"] if item["id"] == model_id]
    if not matches:
        raise KeyError(f"Model not found: {model_id}")
    record = matches[0]
    model_dir = (data_dir() / "models" / model_id).resolve()
    expected_root = (data_dir() / "models").resolve()
    if model_dir.parent != expected_root:
        raise RuntimeError("Refusing to remove a model outside the managed model directory.")
    shutil.rmtree(model_dir, ignore_errors=False)
    items["models"] = [item for item in items["models"] if item["id"] != model_id]
    _write(items)


def resolve_checkpoint(model_id: str) -> Path:
    item = get_model(model_id)
    path = Path(item["path"]).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Model file is missing: {path}")
    return path
