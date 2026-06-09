"""Scan raw LGG data, build manifest, load PyTorch datasets and arbitrary image files."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from paths import DATA_ROOT, MODELS_ROOT


@dataclass
class DatasetSpec:
    id: str
    name: str
    format: str
    data_dir: str
    split_seed: int = 42
    brisc_source: str = "brisc2025"

    @property
    def dir_path(self) -> Path:
        return DATA_ROOT / self.data_dir

    @property
    def manifest_path(self) -> Path:
        return self.dir_path / "manifest.json"


@dataclass
class SliceRecord:
    patient_id: str
    image: str
    mask: str
    has_tumor: bool


@dataclass
class DatasetManifest:
    dataset_id: str
    name: str
    raw_root: str
    manifest_path: str
    seed: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    patients: dict[str, list[str]]
    splits: dict[str, list[SliceRecord]]
    stats: dict[str, int | float]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["splits"] = {k: [asdict(r) for r in v] for k, v in self.splits.items()}
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "DatasetManifest":
        with path.open(encoding="utf-8") as f:
            raw = json.load(f)
        splits = {
            name: [SliceRecord(**item) for item in items]
            for name, items in raw["splits"].items()
        }
        return cls(
            dataset_id=raw["dataset_id"],
            name=raw["name"],
            raw_root=raw["raw_root"],
            manifest_path=raw["manifest_path"],
            seed=raw["seed"],
            train_ratio=raw["train_ratio"],
            val_ratio=raw["val_ratio"],
            test_ratio=raw["test_ratio"],
            patients=raw["patients"],
            splits=splits,
            stats=raw["stats"],
        )


@dataclass
class ScannedDataset:
    id: str
    name: str
    raw_path: Path | None
    manifest_path: Path | None
    ready: bool
    stats: dict[str, int | float | str]


@dataclass
class ScannedModel:
    id: str
    name: str
    path: Path
    architecture: str
    dataset_id: str
    dice: float | None
    created_at: str


@dataclass
class StorageScanResult:
    datasets: list[ScannedDataset]
    models: list[ScannedModel]
    data_root: Path
    models_root: Path


IMAGE_SIZE = (256, 256)


def _is_lgg_raw_root(path: Path) -> bool:
    if not path.is_dir():
        return False
    for child in path.iterdir():
        if child.is_dir() and child.name.startswith("TCGA_"):
            masks = list(child.glob("*_mask.tif"))
            if masks:
                return True
    return False


def find_lgg_raw_roots(dataset_dir: Path) -> list[Path]:
    """Find LGG TCGA raw folders inside a dataset directory."""
    dataset_dir = dataset_dir.resolve()
    roots: list[Path] = []
    candidates = [
        dataset_dir / "raw" / "kaggle_3m",
        dataset_dir / "raw" / "lgg-mri-segmentation" / "kaggle_3m",
        dataset_dir / "kaggle_3m",
    ]
    for path in candidates:
        if _is_lgg_raw_root(path):
            roots.append(path.resolve())

    if _is_lgg_raw_root(dataset_dir):
        roots.append(dataset_dir.resolve())

    if dataset_dir.exists():
        for path in dataset_dir.rglob("kaggle_3m"):
            resolved = path.resolve()
            if _is_lgg_raw_root(path) and resolved not in roots:
                roots.append(resolved)

    return roots


def load_dataset_registry(data_root: Path | None = None) -> list[DatasetSpec]:
    root = (data_root or DATA_ROOT).resolve()
    registry_path = root / "datasets.json"
    specs: list[DatasetSpec] = []

    if registry_path.exists():
        with registry_path.open(encoding="utf-8") as f:
            payload = json.load(f)
        for item in payload.get("datasets", []):
            specs.append(
                DatasetSpec(
                    id=item["id"],
                    name=item["name"],
                    format=item.get("format", "lgg_tcga"),
                    data_dir=item.get("data_dir", item["id"]),
                    split_seed=int(item.get("split_seed", 42)),
                    brisc_source=item.get("brisc_source", "brisc2025"),
                )
            )

    registered_dirs = {spec.data_dir for spec in specs}
    if root.exists():
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            if child.name in registered_dirs or child.name in ("lgg-mri-segmentation", "brisc2025"):
                continue
            if find_lgg_raw_roots(child):
                specs.append(
                    DatasetSpec(
                        id=child.name,
                        name=child.name.replace("_", " "),
                        format="lgg_tcga",
                        data_dir=child.name,
                    )
                )

    return specs


def get_dataset_spec(dataset_id: str, data_root: Path | None = None) -> DatasetSpec:
    for spec in load_dataset_registry(data_root):
        if spec.id == dataset_id:
            return spec
    raise ValueError(f"Unknown dataset: {dataset_id}")


def collect_patient_slices(raw_root: Path) -> dict[str, list[SliceRecord]]:
    patients: dict[str, list[SliceRecord]] = {}
    for patient_dir in sorted(raw_root.iterdir()):
        if not patient_dir.is_dir() or not patient_dir.name.startswith("TCGA_"):
            continue
        records: list[SliceRecord] = []
        for image_path in sorted(patient_dir.glob("*.tif")):
            if image_path.name.endswith("_mask.tif"):
                continue
            mask_path = patient_dir / f"{image_path.stem}_mask.tif"
            if not mask_path.exists():
                continue
            mask_arr = np.array(Image.open(mask_path))
            if mask_arr.ndim == 3:
                mask_arr = mask_arr[..., 0]
            has_tumor = bool((mask_arr > 0).any())
            records.append(
                SliceRecord(
                    patient_id=patient_dir.name,
                    image=str(image_path.resolve()),
                    mask=str(mask_path.resolve()),
                    has_tumor=has_tumor,
                )
            )
        if records:
            patients[patient_dir.name] = records
    return patients


def build_lgg_manifest(
    raw_root: Path,
    manifest_path: Path,
    *,
    dataset_id: str,
    dataset_name: str,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> DatasetManifest:
    raw_root = raw_root.resolve()
    patients = collect_patient_slices(raw_root)
    if not patients:
        raise ValueError(f"No LGG patient folders found in {raw_root}")

    patient_ids = sorted(patients.keys())
    rng = random.Random(seed)
    rng.shuffle(patient_ids)

    n = len(patient_ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val
    if n_test <= 0:
        n_test = max(1, n - n_train - n_val)
        n_val = max(1, n - n_train - n_test)

    split_patients = {
        "train": patient_ids[:n_train],
        "val": patient_ids[n_train : n_train + n_val],
        "test": patient_ids[n_train + n_val :],
    }

    splits: dict[str, list[SliceRecord]] = {k: [] for k in split_patients}
    for split_name, ids in split_patients.items():
        for pid in ids:
            splits[split_name].extend(patients[pid])

    stats = {
        "format": "lgg_tcga",
        "channel_mode": "flair",
        "patients_total": n,
        "patients_train": len(split_patients["train"]),
        "patients_val": len(split_patients["val"]),
        "patients_test": len(split_patients["test"]),
        "slices_train": len(splits["train"]),
        "slices_val": len(splits["val"]),
        "slices_test": len(splits["test"]),
        "slices_with_tumor_train": sum(1 for r in splits["train"] if r.has_tumor),
        "slices_with_tumor_val": sum(1 for r in splits["val"] if r.has_tumor),
        "slices_with_tumor_test": sum(1 for r in splits["test"] if r.has_tumor),
    }

    manifest = DatasetManifest(
        dataset_id=dataset_id,
        name=dataset_name,
        raw_root=str(raw_root),
        manifest_path=str(manifest_path.resolve()),
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        patients={k: list(v) for k, v in split_patients.items()},
        splits=splits,
        stats=stats,
    )
    manifest.save(manifest_path)
    return manifest


def find_brisc_segmentation_root(data_root: Path, *, brisc_source: str = "brisc2025") -> Path:
    seg_root = (data_root / brisc_source / "segmentation_task").resolve()
    for split in ("train", "test"):
        if not (seg_root / split / "images").is_dir():
            raise FileNotFoundError(f"BRISC segmentation images not found: {seg_root / split / 'images'}")
        if not (seg_root / split / "masks").is_dir():
            raise FileNotFoundError(f"BRISC segmentation masks not found: {seg_root / split / 'masks'}")
    return seg_root


def _parse_brisc_filename(stem: str) -> tuple[str, str, str]:
    # brisc2025_train_00001_gl_ax_t1
    parts = stem.split("_")
    if len(parts) < 6:
        raise ValueError(f"Unexpected BRISC filename: {stem}")
    return parts[2], parts[3], parts[4]


def _brisc_slice_record(image_path: Path, mask_path: Path) -> SliceRecord:
    index, tumor, _plane = _parse_brisc_filename(image_path.stem)
    mask_arr = np.array(Image.open(mask_path))
    if mask_arr.ndim == 3:
        mask_arr = mask_arr[..., 0]
    has_tumor = bool((mask_arr > 0).any())
    patient_id = f"brisc_{tumor}_{index}"
    return SliceRecord(
        patient_id=patient_id,
        image=str(image_path.resolve()),
        mask=str(mask_path.resolve()),
        has_tumor=has_tumor,
    )


def collect_brisc_slices(seg_root: Path) -> tuple[list[SliceRecord], list[SliceRecord]]:
    train_records: list[SliceRecord] = []
    test_records: list[SliceRecord] = []

    for split_name, bucket in (("train", train_records), ("test", test_records)):
        img_dir = seg_root / split_name / "images"
        msk_dir = seg_root / split_name / "masks"
        for image_path in sorted(img_dir.glob("*.jpg")):
            mask_path = msk_dir / f"{image_path.stem}.png"
            if not mask_path.exists():
                continue
            bucket.append(_brisc_slice_record(image_path, mask_path))

    if not train_records:
        raise ValueError(f"No BRISC train slices found under {seg_root}")
    if not test_records:
        raise ValueError(f"No BRISC test slices found under {seg_root}")
    return train_records, test_records


def build_brisc_manifest(
    seg_root: Path,
    manifest_path: Path,
    *,
    dataset_id: str,
    dataset_name: str,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> DatasetManifest:
    """Build manifest using official BRISC test split; val is carved from train pool."""
    seg_root = seg_root.resolve()
    train_pool, test_slices = collect_brisc_slices(seg_root)

    train_val_total = max(train_ratio + val_ratio, 1e-6)
    val_fraction = val_ratio / train_val_total
    val_fraction = max(0.05, min(0.35, val_fraction))

    rng = random.Random(seed)
    indices = list(range(len(train_pool)))
    rng.shuffle(indices)

    n_val = int(len(train_pool) * val_fraction)
    n_val = max(1, min(n_val, len(train_pool) - 1))
    val_indices = set(indices[:n_val])
    train_indices = indices[n_val:]

    train_slices = [train_pool[i] for i in train_indices]
    val_slices = [train_pool[i] for i in sorted(val_indices)]

    def _group_patients(records: list[SliceRecord]) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for rec in records:
            grouped.setdefault(rec.patient_id, []).append(rec.patient_id)
        return {k: [k] for k in grouped}

    splits = {"train": train_slices, "val": val_slices, "test": test_slices}
    patients = {
        "train": list(_group_patients(train_slices).keys()),
        "val": list(_group_patients(val_slices).keys()),
        "test": list(_group_patients(test_slices).keys()),
    }

    effective_train_ratio = len(train_slices) / max(len(train_pool), 1)
    effective_val_ratio = len(val_slices) / max(len(train_pool), 1)
    effective_test_ratio = len(test_slices) / max(len(train_pool) + len(test_slices), 1)

    stats: dict[str, int | float | str] = {
        "format": "brisc_seg",
        "channel_mode": "gray",
        "slices_train": len(train_slices),
        "slices_val": len(val_slices),
        "slices_test": len(test_slices),
        "slices_with_tumor_train": sum(1 for r in train_slices if r.has_tumor),
        "slices_with_tumor_val": sum(1 for r in val_slices if r.has_tumor),
        "slices_with_tumor_test": sum(1 for r in test_slices if r.has_tumor),
        "brisc_train_pool": len(train_pool),
        "brisc_official_test": len(test_slices),
        "patients_train": len(patients["train"]),
        "patients_val": len(patients["val"]),
        "patients_test": len(patients["test"]),
    }

    manifest = DatasetManifest(
        dataset_id=dataset_id,
        name=dataset_name,
        raw_root=str(seg_root),
        manifest_path=str(manifest_path.resolve()),
        seed=seed,
        train_ratio=effective_train_ratio,
        val_ratio=effective_val_ratio,
        test_ratio=effective_test_ratio,
        patients=patients,
        splits=splits,
        stats=stats,
    )
    manifest.save(manifest_path)
    return manifest


def manifest_channel_mode(manifest: DatasetManifest) -> str:
    mode = manifest.stats.get("channel_mode", "flair")
    return str(mode)


def _resize(arr: np.ndarray, *, is_mask: bool, image_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    h, w = image_size
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr
    resample = Image.NEAREST if is_mask else Image.BILINEAR
    if arr.ndim == 2:
        out = Image.fromarray(arr).resize((w, h), resample=resample)
        return np.array(out, dtype=np.float32)
    channels = []
    for c in range(arr.shape[-1]):
        out = Image.fromarray(arr[..., c]).resize((w, h), resample=resample)
        channels.append(np.array(out, dtype=np.float32))
    return np.stack(channels, axis=-1)


def _normalize(arr: np.ndarray) -> np.ndarray:
    mean = float(arr.mean())
    std = float(arr.std())
    if std < 1e-6:
        std = 1.0
    return (arr - mean) / std


def preprocess_slice_array(arr: np.ndarray, *, channel: str = "flair") -> np.ndarray:
    """Normalize a slice array to model input tensor layout (C, H, W)."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., None]
    if channel in ("gray", "t1", "grayscale"):
        if arr.ndim == 3:
            arr = arr.mean(axis=-1, keepdims=True)
        else:
            arr = arr[..., None]
    elif channel == "flair":
        channel_idx = 1 if arr.shape[-1] >= 2 else 0
        arr = arr[..., channel_idx : channel_idx + 1]
    elif channel == "all":
        arr = arr[..., :3] if arr.shape[-1] >= 3 else np.repeat(arr, 3, axis=-1)
    else:
        arr = arr[..., :1]

    arr = _resize(arr, is_mask=False)
    arr = _normalize(arr)
    return np.transpose(arr, (2, 0, 1))


def load_image_array(path: Path, *, channel: str = "flair") -> np.ndarray:
    """Load and preprocess a single MRI slice like the training pipeline."""
    arr = np.array(Image.open(path), dtype=np.float32)
    return preprocess_slice_array(arr, channel=channel)


def load_mask_array(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path), dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = (arr > 0).astype(np.float32)
    arr = _resize(arr[..., None], is_mask=True)[..., 0]
    return arr[None, ...]


class ManifestSliceDataset(Dataset):
    def __init__(
        self,
        records: list[SliceRecord],
        *,
        channel: str = "flair",
        image_size: tuple[int, int] = IMAGE_SIZE,
        random_invert: bool = False,
    ) -> None:
        self.records = records
        self.channel = channel
        self.image_size = image_size
        self.random_invert = random_invert

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        record = self.records[index]
        image = load_image_array(Path(record.image), channel=self.channel)
        if self.random_invert and random.random() < 0.5:
            image = -image
        mask = load_mask_array(Path(record.mask))
        return {
            "image": torch.from_numpy(image).float(),
            "mask": torch.from_numpy(mask).float(),
            "patient_id": record.patient_id,
        }


def load_split_dataset(
    manifest: DatasetManifest,
    split: str,
    *,
    channel: str | None = None,
    random_invert: bool = False,
) -> ManifestSliceDataset:
    if split not in manifest.splits:
        raise KeyError(f"Unknown split: {split}")
    use_channel = channel or manifest_channel_mode(manifest)
    return ManifestSliceDataset(
        manifest.splits[split],
        channel=use_channel,
        random_invert=random_invert,
    )


class DataScanner:
    def __init__(self, data_root: Path | None = None, models_root: Path | None = None) -> None:
        self.data_root = (data_root or DATA_ROOT).resolve()
        self.models_root = (models_root or MODELS_ROOT).resolve()

    def list_dataset_specs(self) -> list[DatasetSpec]:
        return load_dataset_registry(self.data_root)

    def scan(self) -> StorageScanResult:
        return StorageScanResult(
            datasets=self._scan_datasets(),
            models=self._scan_models(),
            data_root=self.data_root,
            models_root=self.models_root,
        )

    def _scan_one_dataset(self, spec: DatasetSpec) -> ScannedDataset:
        manifest_path = spec.manifest_path
        stats: dict[str, int | float | str] = {}
        ready = False
        raw_path: Path | None = None

        if spec.format == "brisc_seg":
            try:
                raw_path = find_brisc_segmentation_root(self.data_root, brisc_source=spec.brisc_source)
            except FileNotFoundError:
                raw_path = None
        else:
            raw_roots = find_lgg_raw_roots(spec.dir_path)
            raw_path = raw_roots[0] if raw_roots else None

        if manifest_path.exists():
            manifest = DatasetManifest.load(manifest_path)
            stats = manifest.stats
            ready = True
        elif raw_path is not None:
            if spec.format == "brisc_seg":
                train_n = len(list((raw_path / "train" / "images").glob("*.jpg")))
                test_n = len(list((raw_path / "test" / "images").glob("*.jpg")))
                stats = {"train_slices_found": train_n, "test_slices_found": test_n, "status": "raw_only"}
            else:
                patient_dirs = [p for p in raw_path.iterdir() if p.is_dir() and p.name.startswith("TCGA_")]
                stats = {"patients_found": len(patient_dirs), "status": "raw_only"}

        return ScannedDataset(
            id=spec.id,
            name=spec.name,
            raw_path=raw_path,
            manifest_path=manifest_path if manifest_path.exists() else None,
            ready=ready,
            stats=stats,
        )

    def _scan_datasets(self) -> list[ScannedDataset]:
        specs = self.list_dataset_specs()
        if not specs:
            return [
                ScannedDataset(
                    id="lgg_mri",
                    name="LGG MRI (not configured)",
                    raw_path=None,
                    manifest_path=None,
                    ready=False,
                    stats={"status": "no_datasets_json"},
                )
            ]
        return [self._scan_one_dataset(spec) for spec in specs]

    def _scan_models(self) -> list[ScannedModel]:
        models: list[ScannedModel] = []
        if not self.models_root.exists():
            return models

        for meta_path in sorted(self.models_root.glob("*/meta.json")):
            with meta_path.open(encoding="utf-8") as f:
                meta = json.load(f)
            metrics = meta.get("metrics", {})
            dice = metrics.get("dice", metrics.get("val_dice"))
            models.append(
                ScannedModel(
                    id=meta_path.parent.name,
                    name=meta.get("name", meta_path.parent.name),
                    path=meta_path.parent / meta.get("checkpoint_name", "model.pt"),
                    architecture=meta.get("architecture", "unet2d"),
                    dataset_id=meta.get("dataset_id", "unknown"),
                    dice=float(dice) if dice is not None else None,
                    created_at=meta.get("created_at", ""),
                )
            )
        return models

    def prepare_dataset_splits(
        self,
        dataset_id: str,
        *,
        seed: int = 42,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
    ) -> DatasetManifest:
        spec = get_dataset_spec(dataset_id, self.data_root)

        if spec.format == "brisc_seg":
            seg_root = find_brisc_segmentation_root(self.data_root, brisc_source=spec.brisc_source)
            return build_brisc_manifest(
                seg_root,
                spec.manifest_path,
                dataset_id=spec.id,
                dataset_name=spec.name,
                seed=spec.split_seed,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
            )

        if spec.format != "lgg_tcga":
            raise ValueError(f"Unsupported dataset format: {spec.format}")

        raw_roots = find_lgg_raw_roots(spec.dir_path)
        if not raw_roots:
            raise FileNotFoundError(f"LGG raw data not found under {spec.dir_path}")

        return build_lgg_manifest(
            raw_roots[0],
            spec.manifest_path,
            dataset_id=spec.id,
            dataset_name=spec.name,
            seed=spec.split_seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

    def get_manifest(self, dataset_id: str) -> DatasetManifest:
        spec = get_dataset_spec(dataset_id, self.data_root)
        if not spec.manifest_path.exists():
            raise FileNotFoundError(f"Manifest missing for {dataset_id} — prepare splits first")
        manifest = DatasetManifest.load(spec.manifest_path)
        if manifest.dataset_id != dataset_id:
            raise ValueError(f"Manifest dataset_id mismatch: expected {dataset_id}, got {manifest.dataset_id}")
        return manifest
