"""Deterministic image, OCR, and label utilities for TaxiBoss."""

from __future__ import annotations

import math
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import config


Array = np.ndarray


def ensure_rgb_uint8(image: Array) -> Array:
    """Return an RGB uint8 HWC image."""
    if image is None:
        raise ValueError("image is None")
    if image.ndim != 3:
        raise ValueError(f"expected HWC image, got shape {image.shape}")
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.shape[2] == 3 and image.dtype == np.uint8:
        # Callers in this project pass RGB.  We do not auto-swap BGR here
        # because doing so would hide bugs at API boundaries.
        pass
    else:
        raise ValueError(f"expected 3 or 4 channels, got shape {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def crop_roi(image: Array, roi: config.Roi) -> Array:
    """Crop an image using exact x1, y1, x2, y2 coordinates."""
    image = ensure_rgb_uint8(image)
    height, width = image.shape[:2]
    if roi.x1 < 0 or roi.y1 < 0 or roi.x2 > width or roi.y2 > height:
        raise ValueError(
            f"ROI {asdict(roi)} outside image bounds width={width}, height={height}"
        )
    if roi.x2 <= roi.x1 or roi.y2 <= roi.y1:
        raise ValueError(f"invalid ROI {asdict(roi)}")
    return image[roi.y1 : roi.y2, roi.x1 : roi.x2].copy()


def resize_rgb(image: Array, size: Tuple[int, int]) -> Array:
    """Resize RGB image to (width, height) with deterministic interpolation."""
    image = ensure_rgb_uint8(image)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _hsv_bounds_from_rgb_tolerance(
    spec: config.RgbHsvTolerance,
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], bool]:
    rgb = np.uint8([[list(spec.rgb)]])
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    lower = (
        max(0, h - spec.hue_tol),
        max(0, s - spec.sat_tol),
        max(0, v - spec.val_tol),
    )
    upper = (
        min(179, h + spec.hue_tol),
        min(255, s + spec.sat_tol),
        min(255, v + spec.val_tol),
    )
    wraps_hue = h - spec.hue_tol < 0 or h + spec.hue_tol > 179
    return lower, upper, wraps_hue


def mask_from_hsv_ranges(image_rgb: Array, ranges: Iterable[config.HsvRange]) -> Array:
    """Create a binary mask from HSV lower/upper ranges."""
    image_rgb = ensure_rgb_uint8(image_rgb)
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for spec in ranges:
        lower = np.array(spec.lower, dtype=np.uint8)
        upper = np.array(spec.upper, dtype=np.uint8)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))
    return (mask > 0).astype(np.uint8)


def mask_from_rgb_hsv_tolerances(
    image_rgb: Array, specs: Iterable[config.RgbHsvTolerance]
) -> Array:
    """Create a binary HSV mask around RGB target colors."""
    image_rgb = ensure_rgb_uint8(image_rgb)
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for spec in specs:
        lower, upper, wraps_hue = _hsv_bounds_from_rgb_tolerance(spec)
        if not wraps_hue:
            part = cv2.inRange(
                hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8)
            )
        else:
            # Hue is circular in OpenCV HSV.  Split the threshold across both
            # ends instead of pretending a single interval can wrap.
            h_center = cv2.cvtColor(np.uint8([[list(spec.rgb)]]), cv2.COLOR_RGB2HSV)[
                0, 0, 0
            ]
            low_h = int((int(h_center) - spec.hue_tol) % 180)
            high_h = int((int(h_center) + spec.hue_tol) % 180)
            sat_low, val_low = lower[1], lower[2]
            sat_high, val_high = upper[1], upper[2]
            part_a = cv2.inRange(
                hsv,
                np.array((0, sat_low, val_low), dtype=np.uint8),
                np.array((high_h, sat_high, val_high), dtype=np.uint8),
            )
            part_b = cv2.inRange(
                hsv,
                np.array((low_h, sat_low, val_low), dtype=np.uint8),
                np.array((179, sat_high, val_high), dtype=np.uint8),
            )
            part = cv2.bitwise_or(part_a, part_b)
        mask = cv2.bitwise_or(mask, part)
    return (mask > 0).astype(np.uint8)


def cleanup_mask(mask: Array) -> Array:
    """Apply deterministic morphology and remove tiny connected components."""
    if mask.ndim != 2:
        raise ValueError(f"expected 2D mask, got shape {mask.shape}")
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.MASK_OPEN_KERNEL, config.MASK_OPEN_KERNEL)
    )
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.MASK_CLOSE_KERNEL, config.MASK_CLOSE_KERNEL)
    )
    cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, open_kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (cleaned > 0).astype(np.uint8), connectivity=8
    )
    filtered = np.zeros_like(cleaned, dtype=np.uint8)
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area >= config.MIN_MASK_AREA_PIXELS:
            filtered[labels == label_id] = 1
    return filtered.astype(np.uint8)


def normalize_rgb_mask_tensor(rgb: Array, mask: Array) -> Array:
    """Combine RGB and mask into a normalized CHW float32 tensor."""
    rgb = ensure_rgb_uint8(rgb)
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match image {rgb.shape[:2]}")
    rgb_f = rgb.astype(np.float32) / 255.0
    mask_f = (mask > 0).astype(np.float32)[..., None]
    stacked = np.concatenate([rgb_f, mask_f], axis=2)
    mean = np.asarray(config.RGB_MASK_MEAN, dtype=np.float32).reshape(1, 1, 4)
    std = np.asarray(config.RGB_MASK_STD, dtype=np.float32).reshape(1, 1, 4)
    normalized = (stacked - mean) / std
    return np.transpose(normalized, (2, 0, 1)).astype(np.float32)


def make_main_view_mask(main_rgb_resized: Array) -> Array:
    raw = mask_from_hsv_ranges(main_rgb_resized, config.MAIN_VIEW_HSV_RANGES)
    return cleanup_mask(raw)


def make_minimap_mask(minimap_rgb_resized: Array) -> Array:
    raw = mask_from_rgb_hsv_tolerances(minimap_rgb_resized, config.MINIMAP_ROAD_COLORS)
    return cleanup_mask(raw)


def preprocess_main_view(main_rgb: Array) -> Array:
    resized = resize_rgb(main_rgb, config.MAIN_VIEW_SIZE)
    mask = make_main_view_mask(resized)
    tensor = normalize_rgb_mask_tensor(resized, mask)
    expected = (4, config.MAIN_VIEW_SIZE[1], config.MAIN_VIEW_SIZE[0])
    if tensor.shape != expected:
        raise AssertionError(f"main tensor shape {tensor.shape}, expected {expected}")
    return tensor


def preprocess_minimap(minimap_rgb: Array) -> Array:
    resized = resize_rgb(minimap_rgb, config.MINIMAP_SIZE)
    mask = make_minimap_mask(resized)
    tensor = normalize_rgb_mask_tensor(resized, mask)
    expected = (4, config.MINIMAP_SIZE[1], config.MINIMAP_SIZE[0])
    if tensor.shape != expected:
        raise AssertionError(f"minimap tensor shape {tensor.shape}, expected {expected}")
    return tensor


def normalize_speed(speed: float) -> np.float32:
    if speed is None or not math.isfinite(float(speed)) or float(speed) < 0:
        return np.float32(-1.0)
    return np.float32(min(float(speed), config.SPEED_NORMALIZATION_MAX) / config.SPEED_NORMALIZATION_MAX)


def denormalize_speed(speed_value: float) -> float:
    if speed_value < 0:
        return config.SPEED_MISSING_VALUE
    return float(speed_value) * config.SPEED_NORMALIZATION_MAX


def swap_left_right_labels(labels: Sequence[float]) -> np.ndarray:
    """Swap A and D for horizontally flipped main-view samples."""
    arr = np.asarray(labels, dtype=np.float32).copy()
    if arr.shape != (4,):
        raise ValueError(f"expected label shape (4,), got {arr.shape}")
    arr[1], arr[3] = arr[3], arr[1]
    return arr


def clean_action_labels(labels: Sequence[float]) -> Tuple[np.ndarray, bool, str]:
    """Clean action labels in the fixed [W, A, S, D] order.

    Returns (labels, keep, reason).  Missing or non-binary values are dropped.
    W+S conflicts keep braking/reverse (S).  A+D conflicts are neutralized.
    """
    try:
        arr = np.asarray(labels, dtype=np.float32)
    except (TypeError, ValueError):
        return np.zeros(4, dtype=np.float32), False, "non_numeric_label"
    if arr.shape != (4,):
        return np.zeros(4, dtype=np.float32), False, "wrong_label_shape"
    if not np.all(np.isfinite(arr)):
        return np.zeros(4, dtype=np.float32), False, "non_finite_label"
    if np.any((arr < 0) | (arr > 1)):
        return np.zeros(4, dtype=np.float32), False, "label_outside_binary_range"
    arr = (arr >= 0.5).astype(np.float32)
    reasons = []
    if arr[0] == 1 and arr[2] == 1:
        arr[0] = 0.0
        reasons.append("w_s_conflict_kept_s")
    if arr[1] == 1 and arr[3] == 1:
        arr[1] = 0.0
        arr[3] = 0.0
        reasons.append("a_d_conflict_neutral")
    return arr.astype(np.float32), True, ",".join(reasons) if reasons else "ok"


def parse_speed_text(text: str) -> Optional[float]:
    """Extract a plausible numeric speed from OCR text."""
    if not text:
        return None
    normalized = text.replace(",", ".")
    has_digit = bool(re.search(r"\d", normalized))
    stripped = normalized.strip()
    if has_digit or stripped in {"o", "O", "d", "D", "l", "I", "i", "|"}:
        normalized = normalized.translate(
            str.maketrans(
                {
                    "o": "0",
                    "O": "0",
                    "d": "0",
                    "D": "0",
                    "l": "1",
                    "I": "1",
                    "i": "1",
                    "|": "1",
                }
            )
        )
    matches = re.findall(r"\d+(?:\.\d+)?", normalized)
    if not matches:
        return None
    # Speedometers usually show one dominant number.  Pick the longest token,
    # then first by order for deterministic tie-breaking.
    token = sorted(matches, key=lambda value: (-len(value), matches.index(value)))[0]
    try:
        speed = float(token)
    except ValueError:
        return None
    if not math.isfinite(speed) or speed < 0 or speed > 500:
        return None
    return speed


def focus_speedometer_digits_for_ocr(speed_rgb: Array, padding: int = 4) -> Array:
    """Crop an OCR input tightly around #FF636A speed digits."""
    speed_rgb = ensure_rgb_uint8(speed_rgb)
    mask = mask_from_rgb_hsv_tolerances(speed_rgb, config.SPEED_DIGIT_COLORS) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    height, width = mask.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    filtered = np.zeros_like(mask, dtype=np.uint8)
    min_area = max(1, int(height * width * 0.0002))
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area >= min_area:
            filtered[labels == label_id] = 255

    ys, xs = np.where(filtered > 0)
    if xs.size == 0 or ys.size == 0:
        return speed_rgb.copy()

    pad = max(0, int(padding))
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(width, int(xs.max()) + 1 + pad)
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(height, int(ys.max()) + 1 + pad)
    if x2 <= x1 or y2 <= y1:
        return speed_rgb.copy()
    return speed_rgb[y1:y2, x1:x2].copy()


def _candidate_tesseract_paths() -> Tuple[Path, ...]:
    return (
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    )


def configure_tesseract_cmd():
    """Configure pytesseract from PATH, env vars, or common Windows installs."""
    try:
        import pytesseract  # type: ignore
    except ImportError:
        return None, "pytesseract_not_installed"

    import os

    env_cmd = os.environ.get("TESSERACT_CMD") or os.environ.get("TESSERACT_EXE")
    candidates = []
    if env_cmd:
        candidates.append(Path(env_cmd))
    path_cmd = shutil.which("tesseract")
    if path_cmd:
        candidates.append(Path(path_cmd))
    candidates.extend(_candidate_tesseract_paths())

    for candidate in candidates:
        if candidate.exists():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            return pytesseract, str(candidate)
    return pytesseract, "tesseract_binary_not_found"


def is_tesseract_available() -> Tuple[bool, str]:
    pytesseract, source = configure_tesseract_cmd()
    if pytesseract is None:
        return False, source
    if source == "tesseract_binary_not_found":
        return False, source
    try:
        version = pytesseract.get_tesseract_version()
    except Exception as exc:  # TesseractNotFoundError is not always importable.
        return False, f"{exc.__class__.__name__}: {exc}"
    return True, f"{source} ({version})"


def preprocess_speedometer_for_ocr(speed_rgb: Array) -> Array:
    """Return a conservative binary OCR image containing #FF636A speed digits."""
    speed_rgb = ensure_rgb_uint8(speed_rgb)
    mask = mask_from_rgb_hsv_tolerances(speed_rgb, config.SPEED_DIGIT_COLORS) * 255

    height, width = mask.shape
    center_gate = np.zeros_like(mask, dtype=np.uint8)
    center_gate[:, int(width * 0.04) : int(width * 0.98)] = 255
    mask = cv2.bitwise_and(mask, center_gate)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    min_area = max(3, int(height * width * 0.0004))
    for label_id in range(1, num_labels):
        x, y, w, h, area = stats[label_id]
        if area < min_area or h < max(3, int(height * 0.08)):
            continue
        if h > int(height * 0.96):
            continue
        cleaned[labels == label_id] = 255

    if np.count_nonzero(cleaned) == 0:
        cleaned = mask

    cleaned = cv2.copyMakeBorder(cleaned, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=0)
    processed = cv2.resize(cleaned, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
    processed = cv2.GaussianBlur(processed, (3, 3), 0)
    _, processed = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return processed


def _upscale_binary(mask: Array, scale: float = 4.0) -> Array:
    mask = cv2.copyMakeBorder(mask, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=0)
    processed = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    processed = cv2.GaussianBlur(processed, (3, 3), 0)
    _, processed = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return processed.astype(np.uint8)


def make_speedometer_ocr_variants(speed_rgb: Array) -> List[Tuple[str, Array]]:
    """Create multiple OCR inputs, from light preprocessing to color masking."""
    speed_rgb = ensure_rgb_uint8(speed_rgb)
    variants: List[Tuple[str, Array]] = []

    gray = cv2.cvtColor(speed_rgb, cv2.COLOR_RGB2GRAY)
    gray_big = cv2.resize(gray, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
    gray_big = cv2.GaussianBlur(gray_big, (3, 3), 0)
    _, gray_otsu = cv2.threshold(gray_big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("gray_otsu", gray_otsu.astype(np.uint8)))

    rgb_i16 = speed_rgb.astype(np.int16)
    red_prominent = (
        (rgb_i16[..., 0] >= 140)
        & (rgb_i16[..., 0] - rgb_i16[..., 1] >= 25)
        & (rgb_i16[..., 0] - rgb_i16[..., 2] >= 15)
    ).astype(np.uint8) * 255
    variants.append(("red_prominence", _upscale_binary(red_prominent)))

    color_mask = mask_from_rgb_hsv_tolerances(speed_rgb, config.SPEED_DIGIT_COLORS) * 255
    variants.append(("color_mask_raw", _upscale_binary(color_mask)))
    variants.append(("color_mask_clean", preprocess_speedometer_for_ocr(speed_rgb)))

    # Tesseract sometimes prefers dark text on a bright background.
    variants.append(("color_mask_clean_inverted", cv2.bitwise_not(variants[-1][1])))
    return variants


def ocr_speed_from_crop(speed_rgb: Array) -> Tuple[Optional[float], str]:
    """OCR a speedometer crop.

    pytesseract is optional because the Python package and the Tesseract binary
    are installed separately on Windows.  Missing OCR support is treated as an
    OCR failure so callers can apply the required fallback rule.
    """
    speed_rgb = ensure_rgb_uint8(speed_rgb)
    pytesseract, tesseract_source = configure_tesseract_cmd()
    if pytesseract is None:
        return None, tesseract_source

    configs = (
        "--psm 7 -c tessedit_char_whitelist=0123456789",
        "--psm 8 -c tessedit_char_whitelist=0123456789",
        "--psm 13 -c tessedit_char_whitelist=0123456789",
    )
    attempts = []
    try:
        for variant_name, image in make_speedometer_ocr_variants(speed_rgb):
            for config_str in configs:
                text = pytesseract.image_to_string(image, config=config_str).strip()
                speed = parse_speed_text(text)
                attempts.append(f"{variant_name}:{config_str.split()[1]}:{text!r}")
                if speed is not None:
                    return speed, text
    except Exception as exc:  # TesseractNotFoundError is not always importable.
        return None, f"ocr_error:{exc.__class__.__name__}"
    return None, " | ".join(attempts)


class SpeedOcrFallback:
    """Stateful OCR helper implementing the project fallback rule."""

    def __init__(self) -> None:
        self.last_valid_speed: Optional[float] = None

    def read(self, speed_rgb: Array) -> Tuple[float, str]:
        speed, raw_text = ocr_speed_from_crop(speed_rgb)
        if speed is not None:
            self.last_valid_speed = speed
            return speed, "ocr"
        if self.last_valid_speed is not None:
            return self.last_valid_speed, "fallback_prior"
        return config.SPEED_MISSING_VALUE, f"fallback_default:{raw_text}"
