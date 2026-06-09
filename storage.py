"""Checkpoint registry and active model selection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from paths import MODELS_ROOT


def sanitize_model_id(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name.strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "model"


@dataclass
class ModelRecord:
    id: str
    path: Path
    name: str
    architecture: str
    dataset_id: str
    dice: float | None
    created_at: str
    meta: dict[str, Any]


class ModelStorage:
    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = (models_dir or MODELS_ROOT).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._active_file = self.models_dir / "active_model.json"

    def list_models(self) -> list[ModelRecord]:
        return [self._load_record(meta_path.parent) for meta_path in sorted(self.models_dir.glob("*/meta.json"))]

    def _load_record(self, model_dir: Path) -> ModelRecord:
        meta_path = model_dir / "meta.json"
        with meta_path.open(encoding="utf-8") as f:
            meta = json.load(f)
        checkpoint = model_dir / meta.get("checkpoint_name", "model.pt")
        return ModelRecord(
            id=model_dir.name,
            path=checkpoint,
            name=meta.get("name", model_dir.name),
            architecture=meta.get("architecture", "unet2d"),
            dataset_id=meta.get("dataset_id", "unknown"),
            dice=meta.get("metrics", {}).get("dice"),
            created_at=meta.get("created_at", ""),
            meta=meta,
        )

    def get_active_model_id(self) -> str | None:
        if not self._active_file.exists():
            return None
        with self._active_file.open(encoding="utf-8") as f:
            return json.load(f).get("active_model_id")

    def set_active_model(self, model_id: str) -> ModelRecord:
        model_dir = self.models_dir / model_id
        if not (model_dir / "meta.json").exists():
            raise FileNotFoundError(f"Model not found: {model_id}")
        with self._active_file.open("w", encoding="utf-8") as f:
            json.dump({"active_model_id": model_id}, f, indent=2)
        return self._load_record(model_dir)

    def get_model(self, model_id: str) -> ModelRecord:
        model_dir = self.models_dir / model_id
        if not (model_dir / "meta.json").exists():
            raise FileNotFoundError(f"Model not found: {model_id}")
        return self._load_record(model_dir)

    def register_checkpoint(
        self,
        checkpoint_path: Path,
        *,
        name: str,
        architecture: str,
        dataset_id: str,
        metrics: dict[str, float],
        train_dataset_id: str | None = None,
        preset_id: str | None = None,
        model_id: str | None = None,
    ) -> ModelRecord:
        model_id = sanitize_model_id(model_id or name)
        model_dir = self.models_dir / model_id
        if model_dir.exists():
            raise FileExistsError(f"Model directory already exists: {model_id}")
        model_dir.mkdir(parents=True, exist_ok=False)

        target = model_dir / "model.pt"
        target.write_bytes(checkpoint_path.read_bytes())

        meta = {
            "name": name,
            "architecture": architecture,
            "dataset_id": dataset_id,
            "train_dataset_id": train_dataset_id or dataset_id,
            "preset_id": preset_id or architecture,
            "checkpoint_name": "model.pt",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "metrics": metrics,
        }
        with (model_dir / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        return self._load_record(model_dir)

    def replace_checkpoint(
        self,
        model_id: str,
        checkpoint_path: Path,
        *,
        name: str,
        architecture: str,
        dataset_id: str,
        metrics: dict[str, float],
        train_dataset_id: str | None = None,
        preset_id: str | None = None,
    ) -> ModelRecord:
        """Overwrite existing model directory checkpoint + meta with new values."""
        model_dir = self.models_dir / model_id
        if not (model_dir / "meta.json").exists():
            raise FileNotFoundError(f"Model not found: {model_id}")

        target = model_dir / "model.pt"
        target.write_bytes(checkpoint_path.read_bytes())

        meta = {
            "name": name,
            "architecture": architecture,
            "dataset_id": dataset_id,
            "train_dataset_id": train_dataset_id or dataset_id,
            "preset_id": preset_id or architecture,
            "checkpoint_name": "model.pt",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "metrics": metrics,
        }
        with (model_dir / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        return self._load_record(model_dir)
