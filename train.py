"""Training loop for LGG binary segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_io import DatasetManifest, load_split_dataset
from model import build_model, model_forward
from presets import get_preset


ProgressCallback = Callable[[float, str, dict], None]

PRESENCE_LOSS_WEIGHT = 0.35


@dataclass
class TrainingConfig:
    dataset_id: str
    manifest_path: Path
    preset_id: str
    architecture: str
    in_channels: int
    out_channels: int
    channel: str
    base: int
    presence_head: bool
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int
    num_workers: int


@dataclass
class TrainingResult:
    run_name: str
    checkpoint_path: Path
    metrics: dict[str, float]


def binary_dice_torch(logits, targets, threshold: float = 0.5, eps: float = 1e-6) -> float:
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    targets = (targets > 0.5).float()
    intersection = (preds * targets).sum()
    denom = preds.sum() + targets.sum()
    if denom.item() == 0:
        return 1.0
    return float((2 * intersection + eps) / (denom + eps))


def apply_presence_gate(probs: torch.Tensor, presence_logit: torch.Tensor | None) -> torch.Tensor:
    if presence_logit is None:
        return probs
    present = (torch.sigmoid(presence_logit) >= 0.5).float().view(-1, 1, 1, 1)
    return probs * present


class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice = 1 - ((2 * intersection + 1e-6) / (denom + 1e-6)).mean()
        return self.bce_weight * bce + (1 - self.bce_weight) * dice


class Trainer:
    def __init__(self, config: TrainingConfig, manifest: DatasetManifest) -> None:
        self.config = config
        self.manifest = manifest
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run(self, progress_callback: ProgressCallback | None = None) -> TrainingResult:
        torch.manual_seed(self.config.seed)

        train_ds = load_split_dataset(
            self.manifest, "train", channel=self.config.channel, random_invert=True
        )
        val_ds = load_split_dataset(self.manifest, "val", channel=self.config.channel)

        if progress_callback:
            progress_callback(
                0.01,
                "Datasets ready",
                {
                    "train_slices": len(train_ds),
                    "val_slices": len(val_ds),
                    "device": str(self.device),
                    "preset": self.config.preset_id,
                },
            )

        train_loader = DataLoader(
            train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
        )

        model = build_model(
            self.config.architecture,
            in_channels=self.config.in_channels,
            out_channels=self.config.out_channels,
            base=self.config.base,
            presence_head=self.config.presence_head,
        ).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)
        seg_criterion = DiceBCELoss()

        best_dice = -1.0
        best_state: dict | None = None

        total_epochs = self.config.epochs
        for epoch in range(1, self.config.epochs + 1):
            model.train()
            train_loss = 0.0
            total_train_batches = max(1, len(train_loader))
            log_every = max(1, total_train_batches // 20)
            for batch_idx, batch in enumerate(train_loader, start=1):
                images = batch["image"].to(self.device)
                masks = batch["mask"].to(self.device)
                optimizer.zero_grad(set_to_none=True)

                seg_logits, presence_logit = model_forward(model, images)
                loss = seg_criterion(seg_logits, masks)

                if presence_logit is not None:
                    presence_target = (masks.sum(dim=(1, 2, 3)) > 0).float().unsqueeze(1)
                    loss = loss + PRESENCE_LOSS_WEIGHT * F.binary_cross_entropy_with_logits(
                        presence_logit, presence_target
                    )

                loss.backward()
                optimizer.step()
                train_loss += float(loss.item())
                if progress_callback and (batch_idx == total_train_batches or batch_idx % log_every == 0):
                    epoch_progress = batch_idx / total_train_batches
                    overall_progress = ((epoch - 1) + epoch_progress) / total_epochs
                    progress_callback(
                        overall_progress,
                        f"Epoch {epoch}/{total_epochs} — batch {batch_idx}/{total_train_batches}",
                        {"train_loss_avg": train_loss / batch_idx},
                    )
            train_loss /= max(len(train_loader), 1)

            val_dice = self._evaluate(model, val_loader)
            if val_dice > best_dice:
                best_dice = val_dice
                best_state = {
                    "model_state": model.state_dict(),
                    "config": {
                        "preset_id": self.config.preset_id,
                        "architecture": self.config.architecture,
                        "in_channels": self.config.in_channels,
                        "out_channels": self.config.out_channels,
                        "channel": self.config.channel,
                        "dataset_id": self.config.dataset_id,
                        "base": self.config.base,
                        "presence_head": self.config.presence_head,
                    },
                    "metrics": {"val_dice": val_dice},
                }

            if progress_callback:
                progress_callback(
                    epoch / total_epochs,
                    f"Epoch {epoch}/{total_epochs} — val Dice {val_dice:.4f}",
                    {"train_loss": train_loss, "val_dice": val_dice, "best_val_dice": best_dice},
                )

        if best_state is None:
            raise RuntimeError("Training produced no checkpoint")

        checkpoint_path = Path("/tmp/neuroslop_training_latest.pt")
        torch.save(best_state, checkpoint_path)

        run_name = f"{self.config.dataset_id}_{self.config.preset_id}"
        return TrainingResult(
            run_name=run_name,
            checkpoint_path=checkpoint_path,
            metrics={"dice": best_dice, "val_dice": best_dice},
        )

    @torch.no_grad()
    def _evaluate(self, model: nn.Module, loader: DataLoader) -> float:
        model.eval()
        scores: list[float] = []
        for batch in loader:
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)
            seg_logits, presence_logit = model_forward(model, images)
            probs = apply_presence_gate(torch.sigmoid(seg_logits), presence_logit)
            gated_logits = torch.logit(probs.clamp(1e-6, 1 - 1e-6))
            scores.append(binary_dice_torch(gated_logits, masks))
        return float(sum(scores) / max(len(scores), 1))


def training_config_from_preset(
    preset_id: str,
    *,
    dataset_id: str,
    manifest_path: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int = 42,
    num_workers: int = 0,
    channel: str = "flair",
) -> TrainingConfig:
    preset = get_preset(preset_id)
    return TrainingConfig(
        dataset_id=dataset_id,
        manifest_path=manifest_path,
        preset_id=preset.id,
        architecture=preset.architecture,
        in_channels=1,
        out_channels=1,
        channel=channel,
        base=preset.base,
        presence_head=preset.presence_head,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        num_workers=num_workers,
    )
