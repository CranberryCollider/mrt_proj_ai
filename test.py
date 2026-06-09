"""Evaluate trained model on test split and score arbitrary image files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_io import DatasetManifest, load_image_array, load_mask_array, load_split_dataset, manifest_channel_mode
from model import build_model, model_forward
from train import apply_presence_gate, binary_dice_torch


ProgressCallback = Callable[[float, str, dict], None]


def binary_dice_np(pred: np.ndarray, target: np.ndarray, threshold: float = 0.5, eps: float = 1e-6) -> float:
    p = (pred > threshold).astype(np.uint8)
    t = (target > threshold).astype(np.uint8)
    intersection = (p & t).sum()
    denom = p.sum() + t.sum()
    if denom == 0:
        return 1.0
    return float((2 * intersection + eps) / (denom + eps))


def _normalize_display(image: np.ndarray) -> np.ndarray:
    arr = image.astype(np.float32)
    lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
    if hi <= lo:
        hi = lo + 1.0
    arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (arr * 255).astype(np.uint8)


def _erode(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
        out &= shifted
    return out


def render_overlay(
    image: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray | None = None,
    *,
    alpha: float = 0.45,
) -> np.ndarray:
    base = _normalize_display(image)
    rgb = np.stack([base, base, base], axis=-1).astype(np.float32)

    pred = pred_mask.astype(bool)
    rgb[pred, 0] = np.clip((1 - alpha) * rgb[pred, 0] + alpha * 255, 0, 255)
    rgb[pred, 1] = np.clip((1 - alpha) * rgb[pred, 1], 0, 255)
    rgb[pred, 2] = np.clip((1 - alpha) * rgb[pred, 2], 0, 255)

    if gt_mask is not None:
        gt = gt_mask.astype(bool)
        border = gt & ~_erode(gt)
        rgb[border, 1] = 255
        rgb[border, 0] = np.clip(rgb[border, 0] * 0.5, 0, 255)
        rgb[border, 2] = np.clip(rgb[border, 2] * 0.5, 0, 255)

    return rgb.astype(np.uint8)


def _to_rgb(image: np.ndarray) -> np.ndarray:
    gray = _normalize_display(image)
    return np.stack([gray, gray, gray], axis=-1)


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device | None = None) -> tuple[torch.nn.Module, dict]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = payload["config"]
    state = payload["model_state"]
    architecture = cfg.get("architecture", "unet2d")
    if "presence_head" in cfg:
        presence_head = bool(cfg["presence_head"])
    else:
        presence_head = any(k.startswith("presence_head") for k in state)
    model = build_model(
        architecture,
        in_channels=cfg.get("in_channels", 1),
        out_channels=cfg.get("out_channels", 1),
        base=cfg.get("base", 32),
        presence_head=presence_head,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, cfg


def predict_probs(
    model: torch.nn.Module,
    images: torch.Tensor,
    *,
    polarity_tta: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    seg_logits, presence_logit = model_forward(model, images)
    probs = apply_presence_gate(torch.sigmoid(seg_logits), presence_logit)
    presence_probs = None
    if presence_logit is not None:
        presence_probs = torch.sigmoid(presence_logit)

    if not polarity_tta:
        presence_out = presence_probs.cpu().numpy() if presence_probs is not None else None
        return probs.cpu().numpy(), presence_out

    inv_seg_logits, inv_presence_logit = model_forward(model, -images)
    inv_probs = apply_presence_gate(torch.sigmoid(inv_seg_logits), inv_presence_logit)
    inv_presence_probs = None
    if inv_presence_logit is not None:
        inv_presence_probs = torch.sigmoid(inv_presence_logit)

    merged_probs = probs.clone()
    merged_presence = presence_probs.clone() if presence_probs is not None else None
    for i in range(merged_probs.shape[0]):
        if merged_presence is not None and inv_presence_probs is not None:
            if float(inv_presence_probs[i, 0]) > float(merged_presence[i, 0]):
                merged_probs[i] = inv_probs[i]
                merged_presence[i] = inv_presence_probs[i]
        elif float(inv_probs[i].max()) > float(merged_probs[i].max()):
            merged_probs[i] = inv_probs[i]

    presence_out = merged_presence.cpu().numpy() if merged_presence is not None else None
    return merged_probs.cpu().numpy(), presence_out


@dataclass
class SampleResult:
    patient_id: str
    image_path: str
    dice: float
    original_rgb: np.ndarray
    overlay_rgb: np.ndarray
    has_tumor: bool = True


@dataclass
class TestStats:
    num_slices: int
    mean_dice: float
    median_dice: float
    std_dice: float
    min_dice: float
    max_dice: float
    slices_with_tumor: int
    slices_without_tumor: int
    mean_dice_tumor: float
    mean_dice_empty: float
    false_positive_empty: int
    false_positive_rate_empty: float
    mean_tumor_area_pred: float
    mean_tumor_area_gt: float


@dataclass
class EvaluationResult:
    mean_dice: float
    num_samples: int
    samples: list[SampleResult]
    stats: TestStats


@dataclass
class ScoreResult:
    image_path: str
    tumor_fraction: float
    tumor_pixels: int
    total_pixels: int
    dice: float | None
    tumor_present_pred: bool
    tumor_present_prob: float | None
    original_rgb: np.ndarray
    overlay_rgb: np.ndarray
    pred_mask: np.ndarray


def format_test_summary(stats: TestStats, *, dataset_id: str = "") -> str:
    header = f"=== Итоги теста{f' ({dataset_id})' if dataset_id else ''} ==="
    lines = [
        header,
        f"Срезов всего: {stats.num_slices}",
        f"Dice: mean={stats.mean_dice:.4f} | median={stats.median_dice:.4f} | std={stats.std_dice:.4f}",
        f"Dice min/max: {stats.min_dice:.4f} / {stats.max_dice:.4f}",
        f"С опухолью (GT): {stats.slices_with_tumor} | без опухоли: {stats.slices_without_tumor}",
        f"Dice на срезах с опухолью: {stats.mean_dice_tumor:.4f}",
        f"Dice на чистых срезах: {stats.mean_dice_empty:.4f}",
        f"Ложные срабатывания на чистых: {stats.false_positive_empty}/{max(stats.slices_without_tumor, 1)} "
        f"({stats.false_positive_rate_empty * 100:.1f}%)",
        f"Средняя доля опухоли: pred={stats.mean_tumor_area_pred * 100:.2f}% | GT={stats.mean_tumor_area_gt * 100:.2f}%",
    ]
    return "\n".join(lines)


def _build_test_stats(
    dice_scores: list[float],
    gt_has_tumor: list[bool],
    pred_has_tumor: list[bool],
    gt_areas: list[float],
    pred_areas: list[float],
) -> TestStats:
    arr = np.array(dice_scores, dtype=np.float64)
    tumor_idx = [i for i, h in enumerate(gt_has_tumor) if h]
    empty_idx = [i for i, h in enumerate(gt_has_tumor) if not h]
    fp_empty = sum(1 for i in empty_idx if pred_has_tumor[i])

    return TestStats(
        num_slices=len(dice_scores),
        mean_dice=float(arr.mean()) if len(arr) else 0.0,
        median_dice=float(np.median(arr)) if len(arr) else 0.0,
        std_dice=float(arr.std()) if len(arr) else 0.0,
        min_dice=float(arr.min()) if len(arr) else 0.0,
        max_dice=float(arr.max()) if len(arr) else 0.0,
        slices_with_tumor=len(tumor_idx),
        slices_without_tumor=len(empty_idx),
        mean_dice_tumor=float(np.mean([dice_scores[i] for i in tumor_idx])) if tumor_idx else 0.0,
        mean_dice_empty=float(np.mean([dice_scores[i] for i in empty_idx])) if empty_idx else 0.0,
        false_positive_empty=fp_empty,
        false_positive_rate_empty=fp_empty / max(len(empty_idx), 1),
        mean_tumor_area_pred=float(np.mean(pred_areas)) if pred_areas else 0.0,
        mean_tumor_area_gt=float(np.mean(gt_areas)) if gt_areas else 0.0,
    )


class Evaluator:
    def __init__(
        self,
        manifest: DatasetManifest,
        checkpoint_path: Path,
        *,
        batch_size: int = 8,
        train_dataset_id: str | None = None,
        polarity_tta: bool | None = None,
    ) -> None:
        self.manifest = manifest
        self.checkpoint_path = checkpoint_path
        self.batch_size = batch_size
        self.train_dataset_id = train_dataset_id
        self.polarity_tta = polarity_tta
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run(
        self,
        *,
        max_preview: int | None = 6,
        progress_callback: ProgressCallback | None = None,
    ) -> EvaluationResult:
        model, cfg = load_model_from_checkpoint(self.checkpoint_path, self.device)

        test_channel = manifest_channel_mode(self.manifest)
        cross_dataset = bool(
            self.train_dataset_id and self.train_dataset_id != self.manifest.dataset_id
        )
        use_polarity_tta = self.polarity_tta if self.polarity_tta is not None else cross_dataset

        test_ds = load_split_dataset(self.manifest, "test", channel=test_channel)
        loader = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False)

        dice_scores: list[float] = []
        gt_has_tumor: list[bool] = []
        pred_has_tumor: list[bool] = []
        gt_areas: list[float] = []
        pred_areas: list[float] = []
        previews: list[SampleResult] = []
        seen = 0
        total = len(test_ds)

        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(self.device)
                masks = batch["mask"].to(self.device)
                probs, _presence = predict_probs(model, images, polarity_tta=use_polarity_tta)
                gt = masks.cpu().numpy()

                for i in range(probs.shape[0]):
                    pred = probs[i, 0]
                    target = gt[i, 0]
                    dice = binary_dice_np(pred, target)
                    dice_scores.append(dice)

                    gt_tumor = bool(target.sum() > 0)
                    pred_tumor = bool((pred > 0.5).sum() > 0)
                    gt_has_tumor.append(gt_tumor)
                    pred_has_tumor.append(pred_tumor)
                    gt_areas.append(float(target.sum()) / target.size)
                    pred_areas.append(float((pred > 0.5).sum()) / pred.size)

                    can_add = max_preview is None or len(previews) < max_preview
                    if can_add and gt_tumor:
                        image_np = images[i].detach().cpu().numpy()
                        display = image_np[0] if image_np.shape[0] == 1 else image_np[1]
                        previews.append(
                            SampleResult(
                                patient_id=batch["patient_id"][i],
                                image_path="",
                                dice=dice,
                                original_rgb=_to_rgb(display),
                                overlay_rgb=render_overlay(display, pred > 0.5, target > 0.5),
                                has_tumor=gt_tumor,
                            )
                        )

                seen += probs.shape[0]
                if progress_callback:
                    progress_callback(
                        seen / total,
                        f"Test {seen}/{total}",
                        {"mean_dice_so_far": float(np.mean(dice_scores))},
                    )

        stats = _build_test_stats(dice_scores, gt_has_tumor, pred_has_tumor, gt_areas, pred_areas)
        return EvaluationResult(
            mean_dice=stats.mean_dice,
            num_samples=stats.num_slices,
            samples=previews,
            stats=stats,
        )


def score_image_file(
    checkpoint_path: Path,
    image_path: Path,
    *,
    mask_path: Path | None = None,
    channel: str | None = None,
    polarity_tta: bool = True,
) -> ScoreResult:
    """Run a single MRI file through the trained model and return tumor score + overlay."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(checkpoint_path, device)
    use_channel = channel or cfg.get("channel", "flair")

    image_tensor = torch.from_numpy(load_image_array(image_path, channel=use_channel)).float()
    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        probs, presence_probs = predict_probs(model, image_tensor, polarity_tta=polarity_tta)
        pred = probs[0, 0]

    pred_mask = pred > 0.5
    tumor_pixels = int(pred_mask.sum())
    total_pixels = int(pred_mask.size)
    tumor_fraction = tumor_pixels / max(total_pixels, 1)

    tumor_present_prob = float(presence_probs[0, 0]) if presence_probs is not None else None
    tumor_present_pred = tumor_present_prob >= 0.5 if tumor_present_prob is not None else tumor_pixels > 0

    display = image_tensor.cpu().numpy()[0, 0]
    gt_mask = None
    dice = None
    if mask_path is not None and mask_path.exists():
        gt = load_mask_array(mask_path)[0]
        dice = binary_dice_np(pred, gt)
        gt_mask = gt > 0.5

    return ScoreResult(
        image_path=str(image_path),
        tumor_fraction=float(tumor_fraction),
        tumor_pixels=tumor_pixels,
        total_pixels=total_pixels,
        dice=dice,
        tumor_present_pred=tumor_present_pred,
        tumor_present_prob=tumor_present_prob,
        original_rgb=_to_rgb(display),
        overlay_rgb=render_overlay(display, pred_mask, gt_mask),
        pred_mask=pred_mask,
    )
