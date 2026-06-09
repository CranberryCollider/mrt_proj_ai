"""Scan a flat folder for DICOM files and score each slice with a trained model."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from data_io import preprocess_slice_array
from test import ScoreResult, _to_rgb, load_model_from_checkpoint, predict_probs, render_overlay

try:
    import pydicom
except ImportError:  # pragma: no cover
    pydicom = None  # type: ignore[assignment]

ProgressCallback = Callable[[float, str, dict], None]
ResultCallback = Callable[[ScoreResult, int, int], None]

DICOM_EXTENSIONS = {".dcm", ".dicom", ".ima"}


@dataclass
class DicomFolderResult:
    folder: str
    model_path: str
    channel: str
    results: list[ScoreResult]
    skipped: list[tuple[str, str]]
    errors: list[tuple[str, str]]

    @property
    def num_scored(self) -> int:
        return len(self.results)

    @property
    def num_with_tumor(self) -> int:
        return sum(1 for r in self.results if r.tumor_present_pred)


def _require_pydicom() -> None:
    if pydicom is None:
        raise ImportError(
            "Для работы с DICOM нужен пакет pydicom. Установите: pacman -S python-pydicom"
        )


def is_dicom_file(path: Path) -> bool:
    """Return True if path looks like a DICOM file."""
    if not path.is_file():
        return False

    if path.suffix.lower() in DICOM_EXTENSIONS:
        return True

    try:
        with path.open("rb") as handle:
            handle.seek(128)
            if handle.read(4) == b"DICM":
                return True
    except OSError:
        return False

    if pydicom is not None:
        try:
            pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
            return True
        except Exception:
            return False

    return False


def list_folder_dicom_files(folder: Path) -> list[Path]:
    """Return DICOM files directly inside folder (no subdirectories)."""
    folder = folder.resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    files: list[Path] = []
    for entry in sorted(folder.iterdir()):
        if entry.is_file() and is_dicom_file(entry):
            files.append(entry)
    return files


def load_dicom_pixel_array(path: Path) -> np.ndarray:
    """Load 2D pixel array from a DICOM file."""
    _require_pydicom()
    dataset = pydicom.dcmread(str(path), force=True)
    arr = np.asarray(dataset.pixel_array, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[arr.shape[0] // 2]
    if arr.ndim != 2:
        raise ValueError(f"Unsupported DICOM shape {arr.shape} in {path.name}")
    return arr


def score_dicom_file(
    model: torch.nn.Module,
    cfg: dict,
    path: Path,
    *,
    device: torch.device,
    polarity_tta: bool = True,
) -> ScoreResult:
    channel = cfg.get("channel", "flair")
    pixels = load_dicom_pixel_array(path)
    image_chw = preprocess_slice_array(pixels, channel=channel)
    image_tensor = torch.from_numpy(image_chw).float().unsqueeze(0).to(device)

    with torch.no_grad():
        probs, presence_probs = predict_probs(model, image_tensor, polarity_tta=polarity_tta)
        pred = probs[0, 0]

    pred_mask = pred > 0.5
    tumor_pixels = int(pred_mask.sum())
    total_pixels = int(pred_mask.size)
    tumor_fraction = tumor_pixels / max(total_pixels, 1)

    tumor_present_prob = float(presence_probs[0, 0]) if presence_probs is not None else None
    tumor_present_pred = (
        tumor_present_prob >= 0.5 if tumor_present_prob is not None else tumor_pixels > 0
    )

    display = image_tensor.cpu().numpy()[0, 0]
    return ScoreResult(
        image_path=str(path),
        tumor_fraction=float(tumor_fraction),
        tumor_pixels=tumor_pixels,
        total_pixels=total_pixels,
        dice=None,
        tumor_present_pred=tumor_present_pred,
        tumor_present_prob=tumor_present_prob,
        original_rgb=_to_rgb(display),
        overlay_rgb=render_overlay(display, pred_mask, None),
        pred_mask=pred_mask,
    )


def score_dicom_folder(
    checkpoint_path: Path,
    folder: Path,
    *,
    polarity_tta: bool = True,
    progress_callback: ProgressCallback | None = None,
    result_callback: ResultCallback | None = None,
) -> DicomFolderResult:
    """Score every DICOM file in a single folder level."""
    checkpoint_path = checkpoint_path.resolve()
    folder = folder.resolve()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(checkpoint_path, device)

    candidates = [p for p in folder.iterdir() if p.is_file()]
    dicom_files = [p for p in candidates if is_dicom_file(p)]
    skipped = [(str(p), "не DICOM") for p in candidates if p not in dicom_files]

    results: list[ScoreResult] = []
    errors: list[tuple[str, str]] = []
    total = max(len(dicom_files), 1)

    if progress_callback:
        progress_callback(
            0.0,
            f"Найдено DICOM: {len(dicom_files)}, прочих файлов: {len(skipped)}",
            {"dicom_files": len(dicom_files), "skipped": len(skipped)},
        )

    for index, path in enumerate(dicom_files, start=1):
        try:
            result = score_dicom_file(
                model,
                cfg,
                path,
                device=device,
                polarity_tta=polarity_tta,
            )
            results.append(result)
            if result_callback is not None:
                result_callback(result, index, len(dicom_files))
        except Exception as exc:
            errors.append((str(path), str(exc)))

        if progress_callback:
            progress_callback(
                index / total,
                f"DICOM {index}/{len(dicom_files)}: {path.name}",
                {"scored": len(results), "errors": len(errors)},
            )

    return DicomFolderResult(
        folder=str(folder),
        model_path=str(checkpoint_path),
        channel=str(cfg.get("channel", "flair")),
        results=results,
        skipped=skipped,
        errors=errors,
    )


def format_folder_summary(result: DicomFolderResult) -> str:
    lines = [
        f"=== DICOM-папка: {result.folder} ===",
        f"Обработано DICOM: {result.num_scored}",
        f"С предсказанной опухолью: {result.num_with_tumor}",
        f"Пропущено (не DICOM): {len(result.skipped)}",
        f"Ошибок: {len(result.errors)}",
    ]
    if result.results:
        positives = [r for r in result.results if r.tumor_present_pred]
        if positives:
            lines.append("Файлы с опухолью:")
            for item in positives:
                pct = item.tumor_fraction * 100.0
                lines.append(f"  {Path(item.image_path).name}: {pct:.2f}%")
    if result.errors:
        lines.append("Ошибки:")
        for path, msg in result.errors[:10]:
            lines.append(f"  {Path(path).name}: {msg}")
    return "\n".join(lines)


def save_folder_report(result: DicomFolderResult, output_path: Path) -> None:
    payload = {
        "folder": result.folder,
        "model_path": result.model_path,
        "channel": result.channel,
        "num_scored": result.num_scored,
        "num_with_tumor": result.num_with_tumor,
        "results": [
            {
                "file": r.image_path,
                "tumor_fraction": r.tumor_fraction,
                "tumor_present_pred": r.tumor_present_pred,
                "tumor_present_prob": r.tumor_present_prob,
            }
            for r in result.results
        ],
        "skipped": result.skipped,
        "errors": result.errors,
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score DICOM files in a flat folder")
    parser.add_argument("folder", type=Path, help="Папка с DICOM-файлами (без вложенных каталогов)")
    parser.add_argument("--model", type=Path, required=True, help="Путь к model.pt")
    parser.add_argument("--report", type=Path, default=None, help="Куда сохранить JSON-отчёт")
    parser.add_argument("--no-polarity-tta", action="store_true")
    args = parser.parse_args()

    result = score_dicom_folder(
        args.model,
        args.folder,
        polarity_tta=not args.no_polarity_tta,
        progress_callback=lambda p, msg, _m: print(f"[{p*100:5.1f}%] {msg}"),
    )
    print(format_folder_summary(result))
    if args.report:
        save_folder_report(result, args.report)
        print(f"Отчёт: {args.report}")


if __name__ == "__main__":
    main()
