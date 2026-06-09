"""Training model presets (architecture + hyperparameters)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPreset:
    id: str
    label: str
    architecture: str
    base: int = 32
    presence_head: bool = False


PRESETS: dict[str, ModelPreset] = {
    "unet2d": ModelPreset(
        id="unet2d",
        label="U-Net 2D + детектор опухоли",
        architecture="unet2d",
        base=32,
        presence_head=True,
    ),
    "attention_unet": ModelPreset(
        id="attention_unet",
        label="Attention U-Net",
        architecture="attention_unet",
        base=32,
        presence_head=False,
    ),
}


def list_preset_ids() -> list[str]:
    return list(PRESETS.keys())


def get_preset(preset_id: str) -> ModelPreset:
    if preset_id not in PRESETS:
        raise ValueError(f"Unknown preset: {preset_id}")
    return PRESETS[preset_id]
