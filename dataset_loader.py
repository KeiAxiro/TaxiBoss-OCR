"""Dataset discovery and loading for TaxiBoss driving sessions."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

import config
from vision_utils import (
    clean_action_labels,
    crop_roi,
    normalize_speed,
    preprocess_main_view,
    preprocess_minimap,
    swap_left_right_labels,
)


@dataclass(frozen=True)
class SessionInfo:
    name: str
    path: Path
    csv_path: Path
    cache_path: Path


@dataclass(frozen=True)
class DrivingSample:
    session_name: str
    session_path: Path
    image_path: Path
    image_key: str
    labels: Tuple[float, float, float, float]
    speed: float


IMAGE_COLUMNS = (
    "image_path",
    "image",
    "frame",
    "frame_path",
    "filename",
    "file",
    "screenshot",
)


def discover_sessions(dataset_root: Path = config.DATASET_ROOT) -> List[SessionInfo]:
    """Find session directories recursively by locating CSV logs."""
    dataset_root = Path(dataset_root)
    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset root does not exist: {dataset_root}")

    sessions: List[SessionInfo] = []
    for csv_path in sorted(dataset_root.rglob("*.csv")):
        if csv_path.name.lower() == config.OCR_CACHE_FILENAME.lower():
            continue
        session_path = csv_path.parent
        sessions.append(
            SessionInfo(
                name=session_path.relative_to(dataset_root).as_posix(),
                path=session_path,
                csv_path=csv_path,
                cache_path=session_path / config.OCR_CACHE_FILENAME,
            )
        )
    if not sessions:
        raise FileNotFoundError(
            f"no CSV session logs found under {dataset_root}. Expected ./dataset/<session_name>/*.csv"
        )
    return sessions


def read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with Path(csv_path).open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        return [dict(row) for row in reader]


def find_image_column(row: Dict[str, str]) -> str:
    lowered = {key.lower().strip(): key for key in row.keys()}
    for name in IMAGE_COLUMNS:
        if name in lowered:
            return lowered[name]
    raise ValueError(
        "CSV row has no supported image column. Expected one of: "
        + ", ".join(IMAGE_COLUMNS)
    )


def parse_label_value(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped in {"true", "yes", "pressed", "down"}:
            return 1.0
        if stripped in {"false", "no", "released", "up", ""}:
            return 0.0
        try:
            return float(stripped)
        except ValueError:
            return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def extract_labels(row: Dict[str, str]) -> Tuple[np.ndarray, bool, str]:
    lowered = {key.lower().strip(): key for key in row.keys()}
    values: List[float] = []
    for action in config.ACTION_NAMES:
        source_key = lowered.get(action.lower())
        if source_key is None:
            return np.zeros(4, dtype=np.float32), False, f"missing_label_{action}"
        parsed = parse_label_value(row[source_key])
        if parsed is None:
            return np.zeros(4, dtype=np.float32), False, f"invalid_label_{action}"
        values.append(parsed)
    return clean_action_labels(values)


def resolve_image_path(session_path: Path, dataset_root: Path, value: str) -> Path:
    raw = Path(value.strip().strip('"'))
    candidates: List[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend(
            [
                session_path / raw,
                dataset_root / raw,
                session_path / "images" / raw.name,
                dataset_root / "images" / raw.name,
            ]
        )
    for candidate in candidates:
        if candidate.exists() and candidate.suffix.lower() in config.SUPPORTED_IMAGE_EXTENSIONS:
            return candidate.resolve()
    raise FileNotFoundError(f"image not found for CSV value {value!r} in {session_path}")


def make_image_key(session_path: Path, image_path: Path, original_value: str = "") -> str:
    try:
        return image_path.relative_to(session_path).as_posix()
    except ValueError:
        return original_value.replace("\\", "/") or image_path.name


def load_speed_cache(cache_path: Path) -> Dict[str, float]:
    if not cache_path.exists():
        return {}
    with cache_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    samples = payload.get("samples", {})
    speeds: Dict[str, float] = {}
    for key, entry in samples.items():
        if isinstance(entry, dict):
            speed = entry.get("speed", config.SPEED_MISSING_VALUE)
        else:
            speed = entry
        try:
            speeds[str(key)] = float(speed)
        except (TypeError, ValueError):
            speeds[str(key)] = config.SPEED_MISSING_VALUE
    return speeds


def build_samples_for_session(
    session: SessionInfo, dataset_root: Path = config.DATASET_ROOT
) -> List[DrivingSample]:
    rows = read_csv_rows(session.csv_path)
    speed_cache = load_speed_cache(session.cache_path)
    samples: List[DrivingSample] = []
    last_valid_speed: Optional[float] = None
    dropped_labels = 0

    for row_index, row in enumerate(rows):
        image_column = find_image_column(row)
        image_path = resolve_image_path(session.path, dataset_root, row[image_column])
        image_key = make_image_key(session.path, image_path, row[image_column])
        labels, keep, _reason = extract_labels(row)
        if not keep:
            dropped_labels += 1
            continue

        cached_speed = speed_cache.get(image_key)
        if cached_speed is None:
            # Training deliberately avoids OCR.  Missing cache entries use the
            # same deterministic fallback shape as OCR failures.
            speed = last_valid_speed if last_valid_speed is not None else config.SPEED_MISSING_VALUE
        else:
            speed = float(cached_speed)
            if speed >= 0:
                last_valid_speed = speed
            elif last_valid_speed is not None:
                speed = last_valid_speed
        samples.append(
            DrivingSample(
                session_name=session.name,
                session_path=session.path,
                image_path=image_path,
                image_key=image_key,
                labels=tuple(float(v) for v in labels),
                speed=float(speed),
            )
        )
    if not samples:
        raise ValueError(
            f"session {session.name!r} produced no valid samples "
            f"from {len(rows)} rows; dropped_labels={dropped_labels}"
        )
    return samples


def split_sessions(
    sessions: Sequence[SessionInfo],
    val_fraction: float = config.VALIDATION_FRACTION,
    seed: int = config.RANDOM_SEED,
) -> Tuple[List[SessionInfo], List[SessionInfo]]:
    """Split train/validation by whole sessions."""
    if not sessions:
        raise ValueError("cannot split an empty session list")
    ordered = list(sorted(sessions, key=lambda item: item.name))
    if len(ordered) == 1:
        return ordered, []
    rng = random.Random(seed)
    rng.shuffle(ordered)
    val_count = max(1, int(round(len(ordered) * val_fraction)))
    val_count = min(val_count, len(ordered) - 1)
    val = sorted(ordered[:val_count], key=lambda item: item.name)
    train = sorted(ordered[val_count:], key=lambda item: item.name)
    return train, val


def load_rgb_image(path: Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"failed to read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def augment_main_view_rgb(main_rgb: np.ndarray) -> np.ndarray:
    """Apply slight deterministic-by-seed color jitter to the main view only."""
    alpha = random.uniform(0.9, 1.1)  # contrast
    beta = random.uniform(-10.0, 10.0)  # brightness in uint8 space
    adjusted = np.clip(main_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(adjusted, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= random.uniform(0.9, 1.1)
    hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


class TaxiBossDataset(Dataset):
    def __init__(self, samples: Sequence[DrivingSample], augment: bool = False) -> None:
        self.samples = list(samples)
        self.augment = augment
        if not self.samples:
            raise ValueError("TaxiBossDataset received no samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[index]
        full_rgb = load_rgb_image(sample.image_path)
        main_rgb = crop_roi(full_rgb, config.MAIN_VIEW_ROI)
        minimap_rgb = crop_roi(full_rgb, config.MINIMAP_ROI)
        labels = np.asarray(sample.labels, dtype=np.float32)

        if self.augment:
            if random.random() < 0.5:
                main_rgb = np.ascontiguousarray(np.fliplr(main_rgb))
                labels = swap_left_right_labels(labels)
            main_rgb = augment_main_view_rgb(main_rgb)

        main_tensor = preprocess_main_view(main_rgb)
        minimap_tensor = preprocess_minimap(minimap_rgb)
        speed_tensor = np.asarray([normalize_speed(sample.speed)], dtype=np.float32)

        return {
            "main": torch.from_numpy(main_tensor),
            "minimap": torch.from_numpy(minimap_tensor),
            "speed": torch.from_numpy(speed_tensor),
            "labels": torch.from_numpy(labels.astype(np.float32)),
        }


def build_datasets(
    dataset_root: Path = config.DATASET_ROOT,
    val_fraction: float = config.VALIDATION_FRACTION,
    seed: int = config.RANDOM_SEED,
) -> Tuple[TaxiBossDataset, Optional[TaxiBossDataset], List[SessionInfo], List[SessionInfo]]:
    sessions = discover_sessions(dataset_root)
    train_sessions, val_sessions = split_sessions(sessions, val_fraction=val_fraction, seed=seed)

    train_samples = [
        sample
        for session in train_sessions
        for sample in build_samples_for_session(session, dataset_root)
    ]
    val_samples = [
        sample
        for session in val_sessions
        for sample in build_samples_for_session(session, dataset_root)
    ]
    train_dataset = TaxiBossDataset(train_samples, augment=True)
    val_dataset = TaxiBossDataset(val_samples, augment=False) if val_samples else None
    return train_dataset, val_dataset, train_sessions, val_sessions


def compute_pos_weight(samples: Sequence[DrivingSample]) -> torch.Tensor:
    labels = np.asarray([sample.labels for sample in samples], dtype=np.float32)
    if labels.ndim != 2 or labels.shape[1] != 4:
        raise ValueError(f"expected labels [N,4], got {labels.shape}")
    positives = labels.sum(axis=0)
    negatives = labels.shape[0] - positives
    weights = negatives / np.maximum(positives, 1.0)
    weights = np.clip(weights, 1.0, 20.0)
    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(samples: Sequence[DrivingSample]) -> WeightedRandomSampler:
    """Optional sample weighting for multi-label imbalance."""
    labels = np.asarray([sample.labels for sample in samples], dtype=np.float32)
    class_counts = np.maximum(labels.sum(axis=0), 1.0)
    class_weights = labels.shape[0] / class_counts
    sample_weights = 1.0 + (labels * class_weights).sum(axis=1)
    sample_weights = sample_weights.astype(np.float64)
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def seed_worker(worker_id: int) -> None:
    worker_seed = config.RANDOM_SEED + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
