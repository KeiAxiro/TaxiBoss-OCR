"""One-command CLI for the TaxiBoss data, OCR, training, export, and inference flow."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import config
from dataset_loader import (
    TaxiBossDataset,
    build_datasets,
    compute_pos_weight,
    discover_sessions,
    extract_labels,
    find_image_column,
    load_speed_cache,
    make_image_key,
    make_weighted_sampler,
    read_csv_rows,
    resolve_image_path,
    seed_worker,
)
from model import build_model
from vision_utils import (
    SpeedOcrFallback,
    clean_action_labels,
    crop_roi,
    is_tesseract_available,
    make_main_view_mask,
    make_minimap_mask,
    make_speedometer_ocr_variants,
    normalize_speed,
    ocr_speed_from_crop,
    resize_rgb,
    preprocess_main_view,
    preprocess_minimap,
    preprocess_speedometer_for_ocr,
)


class HelpfulFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


def print_section(title: str) -> None:
    print(f"\n== {title} ==")


def print_kv(key: str, value: object) -> None:
    print(f"  {key:<16} {value}")


def import_keyboard_module():
    try:
        import keyboard  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The 'keyboard' package is required for data collection. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc
    return keyboard


def load_rgb_image(path: Path):
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"failed to read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def crop_roi_with_padding(image: np.ndarray, roi: config.Roi, padding: int = 0) -> np.ndarray:
    image = np.asarray(image)
    height, width = image.shape[:2]
    pad = max(0, int(padding))
    padded_roi = config.Roi(
        x1=max(0, roi.x1 - pad),
        y1=max(0, roi.y1 - pad),
        x2=min(width, roi.x2 + pad),
        y2=min(height, roi.y2 + pad),
    )
    return crop_roi(image, padded_roi)


def configure_opencv_opencl(enabled: bool) -> str:
    if not hasattr(cv2, "ocl"):
        return "opencv_opencl_unavailable"
    cv2.ocl.setUseOpenCL(bool(enabled))
    if not enabled:
        return "opencv_opencl_disabled"
    available = bool(cv2.ocl.haveOpenCL())
    active = bool(cv2.ocl.useOpenCL())
    device = ""
    try:
        device = cv2.ocl.Device_getDefault().name()
    except Exception:
        device = "unknown"
    return f"opencv_opencl available={available} active={active} device={device}"


def describe_ocr_acceleration(use_opencl: bool, workers: int) -> Dict[str, object]:
    return {
        "ocr_engine": "Tesseract CPU",
        "workers": workers,
        "worker_type": "CPU process",
        "opencv_preprocess": "OpenCL requested" if use_opencl else "CPU",
        "gpu_note": (
            "Intel Arc/OpenCL can only help OpenCV preprocessing. "
            "Tesseract digit recognition remains CPU-bound."
        ),
    }


def make_session_name(prefix: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_prefix = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in prefix)
    return f"{clean_prefix}_{stamp}"


def get_key_state(keyboard_module) -> Tuple[int, int, int, int]:
    return tuple(1 if keyboard_module.is_pressed(key) else 0 for key in ("w", "a", "s", "d"))


def clean_runtime_labels(labels: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    w, a, s, d = labels
    if w and s:
        w = 0
    if a and d:
        a = 0
        d = 0
    return w, a, s, d


def validate_monitor(monitor: Dict[str, int]) -> None:
    required_width = max(config.MAIN_VIEW_ROI.x2, config.MINIMAP_ROI.x2, config.SPEEDOMETER_ROI.x2)
    required_height = max(config.MAIN_VIEW_ROI.y2, config.MINIMAP_ROI.y2, config.SPEEDOMETER_ROI.y2)
    if monitor["width"] < required_width or monitor["height"] < required_height:
        raise ValueError(
            f"selected monitor is {monitor['width']}x{monitor['height']}, but configured ROIs "
            f"require at least {required_width}x{required_height}."
        )


def write_metadata(session_dir: Path, args: argparse.Namespace, monitor: Dict[str, int]) -> None:
    payload = {
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "collector_version": 2,
        "monitor": monitor,
        "fps": args.fps,
        "save_idle": args.save_idle,
        "active_only": args.active_only,
        "main_view_roi": config.MAIN_VIEW_ROI.as_tuple(),
        "minimap_roi": config.MINIMAP_ROI.as_tuple(),
        "speedometer_roi": config.SPEEDOMETER_ROI.as_tuple(),
        "label_order": config.ACTION_NAMES,
        "stop_key": config.COLLECTOR_STOP_KEY,
        "pause_key": config.COLLECTOR_PAUSE_KEY,
    }
    with (session_dir / config.COLLECTOR_METADATA_FILENAME).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def screen_to_rgb(frame) -> np.ndarray:
    arr = np.asarray(frame)
    return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)


def save_rgb_png(path: Path, rgb: np.ndarray) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, config.COLLECTOR_PNG_COMPRESSION])
    if not ok:
        raise IOError(f"failed to write screenshot: {path}")


def collect_data(args: argparse.Namespace) -> Path:
    import mss

    keyboard = import_keyboard_module()
    with mss.mss() as sct:
        if args.list_monitors:
            for index, monitor in enumerate(sct.monitors):
                print(f"{index}: {monitor}")
            return args.dataset_root

        session_name = args.session_name or make_session_name(args.prefix)
        session_dir = args.dataset_root / session_name
        image_dir = session_dir / config.COLLECTOR_SCREENSHOT_DIRNAME
        if session_dir.exists():
            raise FileExistsError(f"session already exists: {session_dir}")
        image_dir.mkdir(parents=True, exist_ok=False)
        monitor = dict(sct.monitors[args.monitor])
        validate_monitor(monitor)
        write_metadata(session_dir, args, monitor)

        csv_path = session_dir / config.COLLECTOR_LOG_FILENAME
        frame_interval = 1.0 / max(args.fps, 1.0)
        frame_index = 0
        saved_count = 0
        paused = False
        last_pause_toggle = 0.0
        start_time = time.monotonic()
        stop_at = start_time + args.duration if args.duration else None

        print(f"Session: {session_dir}")
        print(f"Using monitor {args.monitor}: {monitor}")
        print(f"Starting in {args.start_delay:.1f}s. Drive manually.")
        print(f"Press {config.COLLECTOR_PAUSE_KEY.upper()} to pause/resume, {config.COLLECTOR_STOP_KEY.upper()} to stop.")
        time.sleep(args.start_delay)

        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_path", "timestamp_monotonic", "timestamp_local", "frame_index", "W", "A", "S", "D"])

            try:
                next_frame_at = time.monotonic()
                while True:
                    now = time.monotonic()
                    if stop_at is not None and now >= stop_at:
                        break
                    if keyboard.is_pressed(config.COLLECTOR_STOP_KEY):
                        break
                    if keyboard.is_pressed(config.COLLECTOR_PAUSE_KEY) and now - last_pause_toggle > 0.5:
                        paused = not paused
                        last_pause_toggle = now
                        print(f"Collector {'paused' if paused else 'recording'} at saved_count={saved_count}")
                        time.sleep(0.05)
                        continue
                    if now < next_frame_at:
                        time.sleep(min(0.002, next_frame_at - now))
                        continue
                    next_frame_at += frame_interval

                    labels = clean_runtime_labels(get_key_state(keyboard))
                    is_idle = sum(labels) == 0
                    if paused or (args.active_only and is_idle) or (not args.save_idle and is_idle):
                        frame_index += 1
                        continue

                    rgb = screen_to_rgb(sct.grab(monitor))
                    filename = f"frame_{saved_count:08d}.png"
                    relative_path = f"{config.COLLECTOR_SCREENSHOT_DIRNAME}/{filename}"
                    save_rgb_png(image_dir / filename, rgb)
                    writer.writerow([relative_path, f"{now:.6f}", datetime.now().isoformat(timespec="milliseconds"), frame_index, *labels])
                    saved_count += 1
                    frame_index += 1

                    if saved_count % 100 == 0:
                        handle.flush()
                        print(f"Saved {saved_count} frames")
            finally:
                handle.flush()

    print(f"Finished. Saved {saved_count} frames to {session_dir}")
    return session_dir


@dataclass(frozen=True)
class OcrRowResult:
    row_index: int
    image_key: str
    image_path: str
    speed: Optional[float]
    raw_text: str
    error: str


def ocr_cache_row_worker(
    session_path: Path,
    dataset_root: Path,
    row_index: int,
    row: Dict[str, str],
    use_opencl: bool = False,
    ocr_padding: int = 0,
) -> OcrRowResult:
    if use_opencl:
        configure_opencv_opencl(True)
    image_column = find_image_column(row)
    image_path = resolve_image_path(session_path, dataset_root, row[image_column])
    image_key = make_image_key(session_path, image_path, row[image_column])
    full_rgb = load_rgb_image(image_path)
    speed_crop = crop_roi_with_padding(full_rgb, config.SPEEDOMETER_ROI, padding=ocr_padding)
    speed, raw_text = ocr_speed_from_crop(speed_crop)
    return OcrRowResult(row_index, image_key, str(image_path.resolve()), speed, raw_text, "")


def _ocr_cache_row_worker_from_task(task) -> OcrRowResult:
    session_path, dataset_root, row_index, row, use_opencl, ocr_padding = task
    try:
        return ocr_cache_row_worker(session_path, dataset_root, row_index, row, use_opencl, ocr_padding)
    except Exception as exc:
        return OcrRowResult(row_index, f"row_{row_index}", "", None, "", f"{exc.__class__.__name__}: {exc}")


def run_ocr_rows(
    session,
    dataset_root: Path,
    rows: List[Dict[str, str]],
    workers: int = 1,
    use_opencl: bool = False,
    ocr_padding: int = 0,
) -> List[OcrRowResult]:
    tasks = [
        (session.path, dataset_root, row_index, row, use_opencl, ocr_padding)
        for row_index, row in enumerate(rows)
    ]
    if workers <= 1:
        return [_ocr_cache_row_worker_from_task(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_ocr_cache_row_worker_from_task, tasks))
    return sorted(results, key=lambda item: item.row_index)


def build_session_cache(
    session,
    dataset_root: Path,
    workers: int = 1,
    use_opencl: bool = False,
    ocr_padding: int = 0,
) -> Dict[str, object]:
    rows = read_csv_rows(session.csv_path)
    samples: Dict[str, Dict[str, object]] = {}
    failures: List[str] = []
    ocr_fallbacks: List[Dict[str, object]] = []
    last_valid_speed: Optional[float] = None

    for result in run_ocr_rows(
        session,
        dataset_root,
        rows,
        workers=workers,
        use_opencl=use_opencl,
        ocr_padding=ocr_padding,
    ):
        if result.speed is not None:
            speed = float(result.speed)
            source = "ocr"
            last_valid_speed = speed
        else:
            speed = last_valid_speed if last_valid_speed is not None else config.SPEED_MISSING_VALUE
            source = "fallback_prior" if last_valid_speed is not None else "fallback_default"
            reason = result.error or result.raw_text
            failures.append(f"row={result.row_index}: {reason}")

        samples[result.image_key] = {
            "speed": float(speed),
            "source": source,
            "row_index": result.row_index,
            "ocr_raw_text": result.raw_text,
        }
        if source != "ocr":
            ocr_fallbacks.append(
                {
                    "row_index": result.row_index,
                    "image_key": result.image_key,
                    "image_path": result.image_path,
                    "source": source,
                    "speed": float(speed),
                    "ocr_raw_text": result.raw_text,
                    "error": result.error,
                }
            )

    return {
        "version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "csv_path": session.csv_path.name,
        "speedometer_roi": config.SPEEDOMETER_ROI.as_tuple(),
        "speed_digit_color": "#FF636A",
        "fallback_rule": "OCR speed; else last valid speed in session; else -1.0",
        "workers": workers,
        "opencv_opencl": bool(use_opencl),
        "ocr_padding": int(ocr_padding),
        "samples": samples,
        "failures": failures,
        "ocr_fallbacks": ocr_fallbacks,
    }


def precompute_ocr(args: argparse.Namespace) -> None:
    use_opencl = bool(getattr(args, "opencv_opencl", False))
    workers_arg = int(getattr(args, "workers", 1) or 1)
    ocr_padding = max(0, int(getattr(args, "ocr_padding", 0) or 0))
    opencl_status = configure_opencv_opencl(use_opencl)
    print_section("Precompute OCR")
    print_kv("dataset_root", args.dataset_root)
    print_kv("cache_name", args.cache_name)
    print_kv("opencv", opencl_status)
    workers = max(1, workers_arg)
    accel = describe_ocr_acceleration(use_opencl, workers)
    print_kv("ocr_engine", accel["ocr_engine"])
    print_kv("worker_type", accel["worker_type"])
    print_kv("gpu_note", accel["gpu_note"])
    available, tesseract_status = is_tesseract_available()
    if not available and not args.allow_missing_tesseract:
        raise SystemExit(
            "Tesseract OCR is not available, so precompute would write -1 speeds. "
            f"Status: {tesseract_status}. Install Tesseract OCR or use --allow-missing-tesseract intentionally."
        )

    sessions = discover_sessions(args.dataset_root)
    for session in sessions:
        print_section(f"Session: {session.name}")
        print_kv("workers", workers)
        print_kv("ocr_padding", ocr_padding)
        cache = build_session_cache(
            session,
            args.dataset_root,
            workers=workers,
            use_opencl=use_opencl,
            ocr_padding=ocr_padding,
        )
        output_path = session.path / args.cache_name
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print_kv("cache", output_path)
        print_kv("samples", len(cache["samples"]))
        print_kv("fallbacks", len(cache["ocr_fallbacks"]))
        for fallback in cache.get("ocr_fallbacks", []):
            if not isinstance(fallback, dict):
                continue
            print(
                "  fallback "
                f"row={fallback.get('row_index')} source={fallback.get('source')} "
                f"speed={fallback.get('speed')} image={fallback.get('image_path')}"
            )


@dataclass(frozen=True)
class FixSummary:
    cache_path: Path
    scanned: int
    targeted: int
    fixed: int
    unchanged: int
    failures: int
    written: bool
    failure_details: List[Dict[str, object]]


def _rows_by_cache_key(session_path: Path, dataset_root: Path, csv_name: str) -> Tuple[Dict[str, Path], Dict[int, Path]]:
    csv_path = session_path / csv_name
    if not csv_path.exists():
        return {}, {}

    rows = read_csv_rows(csv_path)
    paths: Dict[str, Path] = {}
    paths_by_index: Dict[int, Path] = {}
    for row_index, row in enumerate(rows):
        image_column = find_image_column(row)
        image_path = resolve_image_path(session_path, dataset_root, row[image_column])
        image_key = make_image_key(session_path, image_path, row[image_column])
        paths[image_key] = image_path
        paths_by_index[row_index] = image_path
    return paths, paths_by_index


def resolve_cached_image_path(
    session_path: Path,
    dataset_root: Path,
    image_key: str,
    entry: Dict[str, object],
    rows_by_key: Dict[str, Path],
    rows_by_index: Dict[int, Path],
) -> Path:
    if image_key in rows_by_key:
        return rows_by_key[image_key]

    raw = Path(image_key)
    candidates = [raw] if raw.is_absolute() else [
        session_path / raw,
        dataset_root / raw,
        session_path / "images" / raw.name,
        dataset_root / "images" / raw.name,
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.suffix.lower() in config.SUPPORTED_IMAGE_EXTENSIONS:
            return candidate.resolve()

    row_index = entry.get("row_index")
    if isinstance(row_index, int) and row_index in rows_by_index:
        return rows_by_index[row_index]
    raise FileNotFoundError(f"image not found for cache key {image_key!r}")


def reocr_speed_for_image(image_path: Path, padding: int = 0) -> Tuple[Optional[float], str]:
    full_rgb = load_rgb_image(image_path)
    speed_crop = crop_roi_with_padding(full_rgb, config.SPEEDOMETER_ROI, padding=padding)
    return ocr_speed_from_crop(speed_crop)


def reocr_speed_for_image_mode(image_path: Path, mode: str = "advanced") -> Tuple[Optional[float], str]:
    if mode == "basic":
        return reocr_speed_for_image(image_path, padding=0)
    if mode == "advanced":
        paddings = (0, 4, 8, 12)
    elif mode == "exhaustive":
        paddings = (0, 4, 8, 12, 16, 24)
    else:
        raise ValueError(f"unknown OCR mode {mode!r}; expected basic, advanced, or exhaustive")

    attempts = []
    for padding in paddings:
        speed, raw_text = reocr_speed_for_image(image_path, padding=padding)
        attempts.append(f"pad={padding}:{raw_text}")
        if speed is not None:
            return speed, f"pad={padding}:{raw_text}"
    return None, " | ".join(attempts)


def choose_recomputed_speed(strict_speed: Optional[float], raw_text: str) -> Tuple[Optional[float], str]:
    digits = re.sub(r"\D", "", raw_text or "")
    if len(digits) >= 4:
        try:
            whole_number = int(digits)
            suffix_speed = float(int(digits[-3:]))
        except ValueError:
            whole_number = -1
            suffix_speed = config.SPEED_MISSING_VALUE
        if 0 <= suffix_speed <= 500 and (strict_speed is None or strict_speed < 10 or whole_number > 500):
            return suffix_speed, "ocr_digit_repair"

    if strict_speed is not None:
        return float(strict_speed), "ocr"
    return None, ""


def fix_cache_file(
    cache_path: Path,
    dataset_root: Path,
    *,
    source: str = "fallback_prior",
    dry_run: bool = False,
    backup: bool = False,
    ocr_mode: str = "advanced",
) -> FixSummary:
    session_path = cache_path.parent
    with cache_path.open("r", encoding="utf-8") as handle:
        cache = json.load(handle)

    samples = cache.get("samples", {})
    if not isinstance(samples, dict):
        raise ValueError(f"{cache_path} has no object samples field")

    csv_name = str(cache.get("csv_path") or config.COLLECTOR_LOG_FILENAME)
    rows_by_key, rows_by_index = _rows_by_cache_key(session_path, dataset_root, csv_name)
    failure_details: List[Dict[str, object]] = []
    fixed = 0
    unchanged = 0
    targeted = 0

    for image_key, entry in samples.items():
        if not isinstance(entry, dict) or entry.get("source") != source:
            continue

        targeted += 1
        image_path: Optional[Path] = None
        try:
            image_path = resolve_cached_image_path(session_path, dataset_root, str(image_key), entry, rows_by_key, rows_by_index)
            strict_speed, raw_text = reocr_speed_for_image_mode(image_path, mode=ocr_mode)
            speed, recomputed_source = choose_recomputed_speed(strict_speed, raw_text)
        except Exception as exc:
            unchanged += 1
            failure_details.append(
                {
                    "cache_path": str(cache_path),
                    "image_key": str(image_key),
                    "image_path": str(image_path.resolve()) if image_path is not None else "",
                    "error": f"{exc.__class__.__name__}: {exc}",
                }
            )
            continue

        if speed is None:
            unchanged += 1
            failure_details.append(
                {
                    "cache_path": str(cache_path),
                    "image_key": str(image_key),
                    "image_path": str(image_path.resolve()),
                    "error": f"OCR produced no valid speed; raw={raw_text!r}",
                }
            )
            continue

        old_speed = entry.get("speed")
        entry["speed"] = float(speed)
        entry["source"] = recomputed_source
        entry["recomputed_from_source"] = source
        entry["recomputed_from_speed"] = old_speed
        entry["recomputed_raw_text"] = raw_text
        entry["recomputed_at_utc"] = datetime.now(timezone.utc).isoformat()
        fixed += 1

    if targeted:
        fix_runs = cache.setdefault("fallback_prior_fix_runs", [])
        if isinstance(fix_runs, list):
            fix_runs.append(
                {
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "source": source,
                    "targeted": targeted,
                    "fixed": fixed,
                    "unchanged": unchanged,
                    "failures": [failure["error"] for failure in failure_details],
                }
            )

    written = False
    if fixed and not dry_run:
        if backup:
            backup_path = cache_path.with_suffix(cache_path.suffix + ".bak")
            backup_path.write_text(cache_path.read_text(encoding="utf-8"), encoding="utf-8")
        with cache_path.open("w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=2, sort_keys=True)
            handle.write("\n")
        written = True

    return FixSummary(cache_path, len(samples), targeted, fixed, unchanged, len(failure_details), written, failure_details)


def iter_cache_paths(dataset_root: Path, cache_name: str) -> Iterable[Path]:
    for session in discover_sessions(dataset_root):
        cache_path = session.path / cache_name
        if cache_path.exists():
            yield cache_path


def fix_ocr_cache(args: argparse.Namespace) -> None:
    available, tesseract_status = is_tesseract_available()
    if not available:
        raise SystemExit(
            "Tesseract OCR is not available, so cache entries cannot be fixed. "
            f"Status: {tesseract_status}."
        )

    total_fixed = 0
    total_targeted = 0
    all_failures: List[Dict[str, object]] = []
    print_section("Fix OCR Cache")
    print_kv("dataset_root", args.dataset_root)
    print_kv("cache_name", args.cache_name)
    print_kv("source", args.source)
    print_kv("ocr_mode", args.ocr_mode)
    print_kv("dry_run", args.dry_run)
    for cache_path in iter_cache_paths(args.dataset_root, args.cache_name):
        summary = fix_cache_file(
            cache_path,
            args.dataset_root,
            source=args.source,
            dry_run=args.dry_run,
            backup=args.backup,
            ocr_mode=args.ocr_mode,
        )
        total_fixed += summary.fixed
        total_targeted += summary.targeted
        all_failures.extend(summary.failure_details)
        status = "dry-run" if args.dry_run else ("written" if summary.written else "unchanged")
        print(f"\n  cache: {cache_path}")
        print_kv("status", status)
        print_kv("scanned", summary.scanned)
        print_kv("targeted", summary.targeted)
        print_kv("fixed", summary.fixed)
        print_kv("unchanged", summary.unchanged)
        print_kv("failures", summary.failures)
        for failure in summary.failure_details:
            print(
                "  failed "
                f"key={failure.get('image_key')} "
                f"image={failure.get('image_path')} error={failure.get('error')}"
            )

    if args.failure_list and not args.dry_run:
        args.failure_list.parent.mkdir(parents=True, exist_ok=True)
        with args.failure_list.open("w", encoding="utf-8") as handle:
            json.dump(all_failures, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print_kv("failure_list", f"{args.failure_list} ({len(all_failures)} entries)")
    elif args.failure_list:
        print_kv("failure_list", f"dry-run, not written ({len(all_failures)} entries)")
    print_section("Fix OCR Summary")
    print_kv("targeted", total_targeted)
    print_kv("fixed", total_fixed)


def reset_cache(args: argparse.Namespace) -> None:
    deleted = 0
    candidates: List[Path] = []
    for session in discover_sessions(args.dataset_root):
        cache_path = session.path / args.cache_name
        candidates.append(cache_path)
        if not args.keep_backups:
            candidates.extend(sorted(session.path.glob(f"{args.cache_name}.bak*")))

    seen: set[Path] = set()
    print_section("Reset Cache")
    print_kv("dataset_root", args.dataset_root)
    print_kv("cache_name", args.cache_name)
    print_kv("keep_backups", args.keep_backups)
    print_kv("dry_run", args.dry_run)
    for path in candidates:
        path = path.resolve()
        if path in seen or not path.exists():
            continue
        seen.add(path)
        if args.dry_run:
            print(f"  would_delete    {path}")
            continue
        path.unlink()
        deleted += 1
        print(f"  deleted         {path}")

    if args.dry_run:
        print_kv("would_delete", len(seen))
    else:
        print_kv("deleted", deleted)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():  # type: ignore[attr-defined]
        torch.xpu.manual_seed_all(seed)  # type: ignore[attr-defined]
    torch.use_deterministic_algorithms(False)


def get_device() -> torch.device:
    if hasattr(torch, "xpu") and torch.xpu.is_available():  # type: ignore[attr-defined]
        return torch.device("xpu")
    return torch.device("cpu")


def validate_batch_shapes(batch: Dict[str, torch.Tensor]) -> None:
    expected_main = (4, config.MAIN_VIEW_SIZE[1], config.MAIN_VIEW_SIZE[0])
    expected_minimap = (4, config.MINIMAP_SIZE[1], config.MINIMAP_SIZE[0])
    if tuple(batch["main"].shape[1:]) != expected_main:
        raise AssertionError(f"main batch shape {tuple(batch['main'].shape)}")
    if tuple(batch["minimap"].shape[1:]) != expected_minimap:
        raise AssertionError(f"minimap batch shape {tuple(batch['minimap'].shape)}")
    if tuple(batch["speed"].shape[1:]) != (1,):
        raise AssertionError(f"speed batch shape {tuple(batch['speed'].shape)}")
    if tuple(batch["labels"].shape[1:]) != (4,):
        raise AssertionError(f"label batch shape {tuple(batch['labels'].shape)}")


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=False) for key, value in batch.items()}


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0

    for step, batch in enumerate(loader):
        if step == 0:
            validate_batch_shapes(batch)
        batch = move_batch(batch, device)
        with torch.set_grad_enabled(training):
            logits = model(batch["main"], batch["minimap"], batch["speed"])
            loss = criterion(logits, batch["labels"])
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        batch_size = int(batch["labels"].shape[0])
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
    return total_loss / max(total_samples, 1)


def make_loader(dataset: TaxiBossDataset, train: bool, use_weighted_sampler: bool) -> DataLoader:
    sampler = make_weighted_sampler(dataset.samples) if train and use_weighted_sampler else None
    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=config.NUM_WORKERS,
        pin_memory=False,
        worker_init_fn=seed_worker,
    )


def train_model(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    train_dataset, val_dataset, train_sessions, val_sessions = build_datasets(args.dataset_root, args.val_fraction, args.seed)
    print(f"Train sessions: {[session.name for session in train_sessions]}")
    print(f"Validation sessions: {[session.name for session in val_sessions]}")
    print(f"Train samples: {len(train_dataset)}, validation samples: {len(val_dataset) if val_dataset else 0}")

    train_loader = make_loader(train_dataset, train=True, use_weighted_sampler=args.weighted_sampler)
    val_loader = make_loader(val_dataset, train=False, use_weighted_sampler=False) if val_dataset else None

    model = build_model().to(device)
    pos_weight = compute_pos_weight(train_dataset.samples).to(device)
    print(f"BCE pos_weight [W,A,S,D]: {pos_weight.detach().cpu().tolist()}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=config.WEIGHT_DECAY)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_metric = float("inf")
    best_path = args.output

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device)
        if val_loader is not None:
            val_loss = run_epoch(model, val_loader, criterion, None, device)
            metric = val_loss
            print(f"Epoch {epoch:03d}/{args.epochs}: train_loss={train_loss:.5f} val_loss={val_loss:.5f}")
        else:
            metric = train_loss
            print(f"Epoch {epoch:03d}/{args.epochs}: train_loss={train_loss:.5f} val_loss=NA")

        if metric < best_metric:
            best_metric = metric
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "metric": best_metric,
                "action_names": config.ACTION_NAMES,
                "main_shape": config.MODEL_MAIN_SHAPE,
                "minimap_shape": config.MODEL_MINIMAP_SHAPE,
                "speed_shape": config.MODEL_SPEED_SHAPE,
            }
            torch.save(checkpoint, best_path)
            print(f"Saved best checkpoint: {best_path} metric={best_metric:.5f}")
    return best_path


def load_checkpoint_model(checkpoint_path: Path) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = build_model()
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model


def export_onnx(model: torch.nn.Module, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_main = torch.zeros(config.MODEL_MAIN_SHAPE, dtype=torch.float32)
    dummy_minimap = torch.zeros(config.MODEL_MINIMAP_SHAPE, dtype=torch.float32)
    dummy_speed = torch.zeros(config.MODEL_SPEED_SHAPE, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy_main, dummy_minimap, dummy_speed),
        output_path,
        input_names=["main", "minimap", "speed"],
        output_names=["logits"],
        opset_version=18,
        dynamo=False,
        verbose=False,
        do_constant_folding=True,
        dynamic_axes=None,
    )
    print_kv("onnx", output_path)


def convert_openvino(onnx_path: Path, output_dir: Path) -> Path:
    try:
        import openvino as ov  # type: ignore
    except ImportError as exc:
        raise RuntimeError("openvino package is required for IR conversion") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    model = ov.convert_model(str(onnx_path))
    xml_path = output_dir / "taxiboss_model.xml"
    ov.save_model(model, str(xml_path))
    print_kv("openvino_xml", xml_path)
    return xml_path


def export_model(args: argparse.Namespace) -> None:
    print_section("Export Model")
    print_kv("checkpoint", args.checkpoint)
    model = load_checkpoint_model(args.checkpoint)
    export_onnx(model, args.onnx)
    convert_openvino(args.onnx, args.openvino_dir)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def capture_screen_rgb(sct, monitor) -> np.ndarray:
    frame = np.asarray(sct.grab(monitor))
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)


def release_all_keys(pydirectinput_module) -> None:
    for key in config.KEY_HOLD_NAMES:
        pydirectinput_module.keyUp(key)


def apply_keys(actions: Iterable[int], pydirectinput_module) -> None:
    for key, pressed in zip(config.KEY_HOLD_NAMES, actions):
        if pressed:
            pydirectinput_module.keyDown(key)
        else:
            pydirectinput_module.keyUp(key)


class StuckStateMachine:
    def __init__(self) -> None:
        self.stuck_started_at: float | None = None
        self.cooldown_until: float = 0.0

    def update(self, now: float, speed: float, actions: Tuple[int, int, int, int], pydirectinput_module) -> bool:
        if now < self.cooldown_until:
            self.stuck_started_at = None
            return False
        w_pressed = actions[0] == 1
        speed_zero = 0.0 <= speed <= config.STUCK_ZERO_SPEED
        w_without_motion = w_pressed and 0.0 <= speed < config.STUCK_W_SPEED_THRESHOLD
        stuck_condition = speed_zero or w_without_motion
        if not stuck_condition:
            self.stuck_started_at = None
            return False
        if self.stuck_started_at is None:
            self.stuck_started_at = now
            return False
        if now - self.stuck_started_at <= config.STUCK_SECONDS:
            return False
        release_all_keys(pydirectinput_module)
        pydirectinput_module.click(config.UNSTUCK_BUTTON_X, config.UNSTUCK_BUTTON_Y)
        self.cooldown_until = now + config.UNSTUCK_COOLDOWN_SECONDS
        self.stuck_started_at = None
        return True


class SpeedReader:
    def __init__(self) -> None:
        self.ocr = SpeedOcrFallback()
        self.last_read_at = 0.0
        self.last_speed = config.SPEED_MISSING_VALUE

    def read(self, now: float, speed_rgb: np.ndarray) -> float:
        if now - self.last_read_at >= config.SPEED_OCR_INTERVAL_SEC:
            self.last_speed, _source = self.ocr.read(speed_rgb)
            self.last_read_at = now
        return self.last_speed


class OpenVinoRunner:
    def __init__(self, model_xml: Path, device: str) -> None:
        import openvino as ov  # type: ignore

        core = ov.Core()
        compiled = core.compile_model(str(model_xml), device)
        self.compiled = compiled
        self.inputs = {input_node.get_any_name(): input_node for input_node in compiled.inputs}
        self.output = compiled.outputs[0]
        for required in ("main", "minimap", "speed"):
            if required not in self.inputs:
                raise ValueError(f"OpenVINO model missing input {required!r}")

    def infer(self, main: np.ndarray, minimap: np.ndarray, speed: np.ndarray) -> np.ndarray:
        result = self.compiled({self.inputs["main"]: main, self.inputs["minimap"]: minimap, self.inputs["speed"]: speed})[self.output]
        return np.asarray(result, dtype=np.float32)


def logits_to_actions(logits_buffer: Deque[np.ndarray]) -> Tuple[int, int, int, int]:
    smoothed_logits = np.mean(np.stack(list(logits_buffer), axis=0), axis=0)
    probs = sigmoid(smoothed_logits)
    raw = (probs >= config.ACTION_THRESHOLD).astype(np.float32)
    cleaned, keep, _reason = clean_action_labels(raw)
    if not keep:
        cleaned = np.zeros(4, dtype=np.float32)
    return tuple(int(value) for value in cleaned.tolist())  # type: ignore[return-value]


def preprocess_frame(full_rgb: np.ndarray, speed_reader: SpeedReader, now: float):
    main_crop = crop_roi(full_rgb, config.MAIN_VIEW_ROI)
    minimap_crop = crop_roi(full_rgb, config.MINIMAP_ROI)
    speed_crop = crop_roi(full_rgb, config.SPEEDOMETER_ROI)
    speed = speed_reader.read(now, speed_crop)
    main = preprocess_main_view(main_crop)[None, ...]
    minimap = preprocess_minimap(minimap_crop)[None, ...]
    speed_tensor = np.asarray([[normalize_speed(speed)]], dtype=np.float32)
    return main, minimap, speed_tensor, speed


def run_inference(args: argparse.Namespace) -> None:
    import mss
    import pydirectinput

    pydirectinput.PAUSE = 0.0
    runner = OpenVinoRunner(args.model_xml, args.device)
    speed_reader = SpeedReader()
    stuck = StuckStateMachine()
    logits_buffer: Deque[np.ndarray] = deque(maxlen=config.SMOOTHING_WINDOW)
    min_frame_time = 1.0 / max(args.fps_limit, 1.0)

    with mss.mss() as sct:
        monitor = sct.monitors[args.monitor]
        print(f"Starting TaxiBoss inference on monitor {args.monitor}: {monitor}")
        print("Press Ctrl+C in this terminal to stop.")
        release_all_keys(pydirectinput)
        try:
            while True:
                frame_start = time.monotonic()
                full_rgb = capture_screen_rgb(sct, monitor)
                main_tensor, minimap_tensor, speed_tensor, speed = preprocess_frame(full_rgb, speed_reader, frame_start)
                logits = runner.infer(main_tensor, minimap_tensor, speed_tensor)[0]
                logits_buffer.append(logits)
                actions = logits_to_actions(logits_buffer)
                recovered = stuck.update(frame_start, speed, actions, pydirectinput)
                if not recovered and frame_start >= stuck.cooldown_until:
                    apply_keys(actions, pydirectinput)
                elapsed = time.monotonic() - frame_start
                if elapsed < min_frame_time:
                    time.sleep(min_frame_time - elapsed)
        except KeyboardInterrupt:
            print("Stopping inference.")
        finally:
            release_all_keys(pydirectinput)


def write_roi_debug_images(image_path: Path, output_dir: Path) -> Dict[str, Path]:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"failed to read image: {image_path}")

    full_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    height, width = image_bgr.shape[:2]
    rois = {
        "main_view": config.MAIN_VIEW_ROI,
        "minimap": config.MINIMAP_ROI,
        "speedometer": config.SPEEDOMETER_ROI,
    }
    for name, roi in rois.items():
        if roi.x1 < 0 or roi.y1 < 0 or roi.x2 > width or roi.y2 > height:
            raise ValueError(f"{name} ROI {roi.as_tuple()} outside image bounds width={width}, height={height}")

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated = image_bgr.copy()
    colors = {
        "main_view": (0, 255, 0),
        "minimap": (255, 0, 0),
        "speedometer": (0, 0, 255),
    }
    for name, roi in rois.items():
        color = colors[name]
        cv2.rectangle(annotated, (roi.x1, roi.y1), (roi.x2 - 1, roi.y2 - 1), color, 4)
        cv2.putText(
            annotated,
            name,
            (max(0, roi.x1), max(30, roi.y1 - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
            cv2.LINE_AA,
        )

    main_crop_rgb = crop_roi(full_rgb, config.MAIN_VIEW_ROI)
    minimap_crop_rgb = crop_roi(full_rgb, config.MINIMAP_ROI)
    speed_crop_rgb = crop_roi(full_rgb, config.SPEEDOMETER_ROI)
    main_resized_rgb = resize_rgb(main_crop_rgb, config.MAIN_VIEW_SIZE)
    minimap_resized_rgb = resize_rgb(minimap_crop_rgb, config.MINIMAP_SIZE)
    main_mask = make_main_view_mask(main_resized_rgb) * 255
    minimap_mask = make_minimap_mask(minimap_resized_rgb) * 255
    speed_zoom_bgr = cv2.resize(cv2.cvtColor(speed_crop_rgb, cv2.COLOR_RGB2BGR), None, fx=4.0, fy=4.0, interpolation=cv2.INTER_NEAREST)
    speed_threshold = preprocess_speedometer_for_ocr(speed_crop_rgb)
    speed_variants = make_speedometer_ocr_variants(speed_crop_rgb)
    speed, raw_text = ocr_speed_from_crop(speed_crop_rgb)
    tesseract_available, tesseract_status = is_tesseract_available()

    outputs = {
        "full_annotated": output_dir / "all_rois_full.png",
        "main_view_crop": output_dir / "main_view_crop.png",
        "main_view_resized": output_dir / "main_view_resized.png",
        "main_view_mask": output_dir / "main_view_mask.png",
        "minimap_crop": output_dir / "minimap_crop.png",
        "minimap_resized": output_dir / "minimap_resized.png",
        "minimap_mask": output_dir / "minimap_mask.png",
        "speedometer_crop": output_dir / "speedometer_crop.png",
        "speedometer_zoom": output_dir / "speedometer_zoom4x.png",
        "speedometer_threshold": output_dir / "speedometer_ocr_threshold.png",
        "speedometer_ocr": output_dir / "speedometer_ocr.json",
    }
    for variant_name, _variant_image in speed_variants:
        outputs[f"speedometer_variant_{variant_name}"] = output_dir / f"speedometer_ocr_{variant_name}.png"
    assert cv2.imwrite(str(outputs["full_annotated"]), annotated)
    assert cv2.imwrite(str(outputs["main_view_crop"]), cv2.cvtColor(main_crop_rgb, cv2.COLOR_RGB2BGR))
    assert cv2.imwrite(str(outputs["main_view_resized"]), cv2.cvtColor(main_resized_rgb, cv2.COLOR_RGB2BGR))
    assert cv2.imwrite(str(outputs["main_view_mask"]), main_mask)
    assert cv2.imwrite(str(outputs["minimap_crop"]), cv2.cvtColor(minimap_crop_rgb, cv2.COLOR_RGB2BGR))
    assert cv2.imwrite(str(outputs["minimap_resized"]), cv2.cvtColor(minimap_resized_rgb, cv2.COLOR_RGB2BGR))
    assert cv2.imwrite(str(outputs["minimap_mask"]), minimap_mask)
    assert cv2.imwrite(str(outputs["speedometer_crop"]), cv2.cvtColor(speed_crop_rgb, cv2.COLOR_RGB2BGR))
    assert cv2.imwrite(str(outputs["speedometer_zoom"]), speed_zoom_bgr)
    assert cv2.imwrite(str(outputs["speedometer_threshold"]), speed_threshold)
    variant_summary = {}
    for variant_name, variant_image in speed_variants:
        assert cv2.imwrite(str(outputs[f"speedometer_variant_{variant_name}"]), variant_image)
        variant_summary[variant_name] = {
            "path": str(outputs[f"speedometer_variant_{variant_name}"]),
            "nonzero_pixels": int(np.count_nonzero(variant_image)),
        }
    payload = {
        "image": str(image_path.resolve()),
        "speed": speed,
        "raw_text": raw_text,
        "tesseract_available": tesseract_available,
        "tesseract_status": tesseract_status,
        "speed_digit_color": "#FF636A",
        "ocr_variants": variant_summary,
        "rois": {name: roi.as_tuple() for name, roi in rois.items()},
    }
    with outputs["speedometer_ocr"].open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return outputs


def write_speedometer_roi_debug_images(image_path: Path, output_dir: Path) -> Dict[str, Path]:
    return write_roi_debug_images(image_path, output_dir)


def debug_roi(args: argparse.Namespace) -> None:
    outputs = write_roi_debug_images(args.image, args.output_dir)
    for name, path in outputs.items():
        print(f"{name}: {path}")


def audit_dataset(args: argparse.Namespace) -> None:
    sessions = discover_sessions(args.dataset_root)
    row_total = 0
    valid_total = 0
    label_sum = np.zeros(4, dtype=float)
    source_counts: Counter[str] = Counter()
    cache_missing = 0
    image_missing = 0
    errors: List[str] = []

    for session in sessions:
        rows = read_csv_rows(session.csv_path)
        row_total += len(rows)
        speed_cache = load_speed_cache(session.cache_path)
        cache_payload = {}
        if session.cache_path.exists():
            with session.cache_path.open("r", encoding="utf-8") as handle:
                cache_payload = json.load(handle).get("samples", {})
        for index, row in enumerate(rows):
            try:
                column = find_image_column(row)
                image_path = resolve_image_path(session.path, args.dataset_root, row[column])
                image_key = make_image_key(session.path, image_path, row[column])
            except Exception as exc:
                image_missing += 1
                errors.append(f"{session.name} row {index}: {exc}")
                continue

            labels, keep, _reason = extract_labels(row)
            if keep:
                valid_total += 1
                label_sum += labels
            if image_key not in speed_cache:
                cache_missing += 1
            entry = cache_payload.get(image_key)
            if isinstance(entry, dict):
                source_counts[str(entry.get("source", "unknown"))] += 1
            elif image_key in cache_payload:
                source_counts["legacy_scalar"] += 1
            else:
                source_counts["missing_cache_entry"] += 1

    print_section("Dataset Audit")
    print_kv("dataset_root", args.dataset_root)
    print_kv("sessions", len(sessions))
    print_kv("rows", row_total)
    print_kv("valid_labels", valid_total)
    print_kv("invalid_labels", row_total - valid_total)
    print_kv("label_counts", [int(value) for value in label_sum.tolist()])
    print_kv("label_rates", [round(float(value) / max(valid_total, 1), 3) for value in label_sum.tolist()])
    print_kv("speed_sources", dict(source_counts))
    print_kv("cache_missing", cache_missing)
    print_kv("image_missing", image_missing)
    for error in errors[:10]:
        print(f"  error           {error}")


def add_collect_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "collect",
        help="collect full screenshots and W/A/S/D labels",
        description=(
            "Record full screenshots and keyboard labels while you drive manually. "
            "The dataset folder structure stays compatible with the existing loader."
        ),
        formatter_class=HelpfulFormatter,
    )
    parser.add_argument("--dataset-root", type=Path, default=config.DATASET_ROOT, help="dataset root where a new session folder is created")
    parser.add_argument("--session-name", type=str, default="", help="exact session folder name; empty creates one from --prefix and timestamp")
    parser.add_argument("--prefix", type=str, default="session", help="prefix for auto-generated session names")
    parser.add_argument("--monitor", type=int, default=1, help="mss monitor index to capture")
    parser.add_argument("--list-monitors", action="store_true", help="print available mss monitors and exit")
    parser.add_argument("--fps", type=float, default=config.COLLECTOR_FPS, help="target screenshot capture FPS")
    parser.add_argument("--start-delay", type=float, default=config.COLLECTOR_START_DELAY_SECONDS, help="seconds to wait before recording starts")
    parser.add_argument("--duration", type=float, default=0.0, help="optional recording duration in seconds; 0 records until stopped")
    parser.add_argument("--save-idle", action="store_true", help="save frames where no W/A/S/D key is pressed")
    parser.add_argument("--active-only", action="store_true", help="legacy alias for skipping idle frames")
    parser.set_defaults(func=collect_data)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "TaxiBoss autonomous-driving pipeline. Use one subcommand for each workflow: "
            "collect data, OCR speed caches, repair cache rows, train, export, infer, or debug ROIs."
        ),
        epilog=(
            "Examples:\n"
            "  python taxiboss.py collect --monitor 1\n"
            "  python taxiboss.py precompute-ocr\n"
            "  python taxiboss.py debug-roi dataset\\session_x\\images\\frame_00000030.png\n"
            "  python taxiboss.py reset-cache --dry-run\n"
            "  python taxiboss.py train --epochs 20\n"
            "  python taxiboss.py export\n"
            "  python taxiboss.py infer --monitor 1\n"
        ),
        formatter_class=HelpfulFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    add_collect_parser(subparsers)

    precompute = subparsers.add_parser(
        "precompute-ocr",
        help="write session_cache.json speed OCR cache files",
        description=(
            "Crop SPEEDOMETER_ROI from every dataset image, OCR the #FF636A speed digits, "
            "and write one cache file per session.\n\n"
            "OCR uses several preprocessing variants: gray_otsu, red_prominence, "
            "color_mask_raw, color_mask_clean, and inverted clean mask. Fallback rows "
            "are printed with image paths so you can inspect or edit them manually."
        ),
        formatter_class=HelpfulFormatter,
    )
    precompute.add_argument("--dataset-root", type=Path, default=config.DATASET_ROOT, help="dataset root containing session folders")
    precompute.add_argument("--cache-name", type=str, default=config.OCR_CACHE_FILENAME, help="cache filename written inside each session")
    precompute.add_argument("--allow-missing-tesseract", action="store_true", help="allow cache generation even when OCR binary is missing")
    precompute.add_argument(
        "--workers",
        type=int,
        default=max(1, min(os.cpu_count() or 1, 4)),
        help="parallel OCR worker processes; use 1 for easier debugging",
    )
    precompute.add_argument(
        "--opencv-opencl",
        action="store_true",
        help=(
            "request OpenCV OpenCL for preprocessing only; Tesseract OCR remains CPU-bound, "
            "so CPU workers will still be used"
        ),
    )
    precompute.add_argument(
        "--ocr-padding",
        type=int,
        default=0,
        help="expand SPEEDOMETER_ROI by this many pixels before OCR; useful only if digits are clipped",
    )
    precompute.set_defaults(func=precompute_ocr)

    fix = subparsers.add_parser(
        "fix-ocr-cache",
        help="re-OCR cache entries with a selected source",
        description=(
            "Reprocess cache entries whose source matches --source.\n\n"
            "Modes:\n"
            "  basic      exact configured SPEEDOMETER_ROI only\n"
            "  advanced   tries ROI padding 0, 4, 8, and 12 pixels\n"
            "  exhaustive tries ROI padding 0, 4, 8, 12, 16, and 24 pixels\n\n"
            "Failed rows print image paths so you can open the screenshot and edit session_cache.json manually."
        ),
        formatter_class=HelpfulFormatter,
    )
    fix.add_argument("--dataset-root", type=Path, default=config.DATASET_ROOT, help="dataset root containing session folders")
    fix.add_argument("--cache-name", type=str, default=config.OCR_CACHE_FILENAME, help="cache filename to edit inside each session")
    fix.add_argument("--source", type=str, default="fallback_prior", help="only re-OCR entries with this source")
    fix.add_argument("--dry-run", action="store_true", help="scan and print results without writing cache files")
    fix.add_argument("--backup", action="store_true", help="write .bak copy before editing a cache file")
    fix.add_argument(
        "--ocr-mode",
        choices=("basic", "advanced", "exhaustive"),
        default="advanced",
        help="how hard to try OCR during cache repair",
    )
    fix.add_argument("--failure-list", type=Path, default=config.ARTIFACT_DIR / "fallback_prior_failures.json", help="JSON file containing failed OCR rows and image paths")
    fix.set_defaults(func=fix_ocr_cache)

    reset = subparsers.add_parser(
        "reset-cache",
        help="delete session OCR cache files and backup files",
        description="Delete session_cache.json files under dataset sessions. By default .bak backups are deleted too.",
        formatter_class=HelpfulFormatter,
    )
    reset.add_argument("--dataset-root", type=Path, default=config.DATASET_ROOT, help="dataset root containing session folders")
    reset.add_argument("--cache-name", type=str, default=config.OCR_CACHE_FILENAME, help="cache filename to delete inside each session")
    reset.add_argument("--keep-backups", action="store_true", help="delete only main cache files, keeping .bak backup files")
    reset.add_argument("--dry-run", action="store_true", help="print files that would be deleted without deleting them")
    reset.set_defaults(func=reset_cache)

    train = subparsers.add_parser("train", help="train the action model", formatter_class=HelpfulFormatter)
    train.add_argument("--dataset-root", type=Path, default=config.DATASET_ROOT, help="dataset root containing session folders")
    train.add_argument("--output", type=Path, default=config.CHECKPOINT_PATH, help="checkpoint path to write")
    train.add_argument("--epochs", type=int, default=config.NUM_EPOCHS, help="number of training epochs")
    train.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE, help="AdamW learning rate")
    train.add_argument("--val-fraction", type=float, default=config.VALIDATION_FRACTION, help="fraction of sessions used for validation")
    train.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="random seed for split and training")
    train.add_argument("--weighted-sampler", action="store_true", help="sample rare action combinations more often")
    train.set_defaults(func=train_model)

    export = subparsers.add_parser("export", help="export checkpoint to ONNX and OpenVINO IR", formatter_class=HelpfulFormatter)
    export.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH, help="trained PyTorch checkpoint to export")
    export.add_argument("--onnx", type=Path, default=config.ONNX_PATH, help="ONNX output path")
    export.add_argument("--openvino-dir", type=Path, default=config.OPENVINO_DIR, help="OpenVINO IR output directory")
    export.set_defaults(func=export_model)

    infer = subparsers.add_parser("infer", help="run real-time OpenVINO inference and keyboard control", formatter_class=HelpfulFormatter)
    infer.add_argument("--model-xml", type=Path, default=config.OPENVINO_DIR / "taxiboss_model.xml", help="OpenVINO .xml model path")
    infer.add_argument("--device", type=str, default="AUTO", help="OpenVINO device such as AUTO, CPU, GPU, or NPU")
    infer.add_argument("--monitor", type=int, default=1, help="mss monitor index used for screen capture")
    infer.add_argument("--fps-limit", type=float, default=config.INFERENCE_FPS_LIMIT, help="maximum inference loop FPS")
    infer.set_defaults(func=run_inference)

    debug = subparsers.add_parser(
        "debug-roi",
        help="write all ROI crops, masks, and speedometer OCR result",
        description=(
            "Create debug images for MAIN_VIEW_ROI, MINIMAP_ROI, and SPEEDOMETER_ROI. "
            "Also writes speedometer_ocr.json with raw OCR text and parsed speed."
        ),
        formatter_class=HelpfulFormatter,
    )
    debug.add_argument("image", type=Path, help="full screenshot image to inspect")
    debug.add_argument("--output-dir", type=Path, default=config.ARTIFACT_DIR / "roi_debug", help="directory for debug images and speedometer_ocr.json")
    debug.set_defaults(func=debug_roi)

    audit = subparsers.add_parser("audit", help="summarize dataset labels, cache coverage, and OCR sources", formatter_class=HelpfulFormatter)
    audit.add_argument("--dataset-root", type=Path, default=config.DATASET_ROOT, help="dataset root containing session folders")
    audit.set_defaults(func=audit_dataset)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
