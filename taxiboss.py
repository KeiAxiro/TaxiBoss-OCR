"""One-command CLI for the TaxiBoss data, OCR, training, export, and inference flow."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import time
import urllib.request
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
    focus_speedometer_digits_for_ocr,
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


OCR_0012_CHARS = "0123456789abcdefghijklmnopqrstuvwxyz#"
OCR_0012_URLS = {
    "FP16": {
        "xml": "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/text-recognition-0012/FP16/text-recognition-0012.xml",
        "bin": "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/text-recognition-0012/FP16/text-recognition-0012.bin",
    },
    "FP32": {
        "xml": "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/text-recognition-0012/FP32/text-recognition-0012.xml",
        "bin": "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/text-recognition-0012/FP32/text-recognition-0012.bin",
    },
}


def print_section(title: str) -> None:
    print(f"\n== {title} ==", flush=True)


def print_kv(key: str, value: object) -> None:
    print(f"  {key:<16} {value}", flush=True)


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


def describe_ocr_acceleration(use_opencl: bool, workers: int, engine: str, device: str) -> Dict[str, object]:
    if engine == "openvino":
        return {
            "ocr_engine": "OpenVINO AI OCR",
            "workers": 1,
            "worker_type": "OpenVINO compiled model",
            "opencv_preprocess": "OpenCL requested" if use_opencl else "CPU",
            "gpu_note": f"OCR inference runs on OpenVINO device {device}; Tesseract is used only when fallback is enabled.",
        }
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


def resolve_ocr_model_xml(
    model_name: str = config.OCR_MODEL_NAME,
    precision: str = config.OCR_MODEL_PRECISION,
    model_xml: Optional[Path] = None,
) -> Path:
    if model_xml is not None:
        return Path(model_xml)
    return config.OCR_MODEL_DIR / model_name / precision / f"{model_name}.xml"


def download_text_recognition_0012(precision: str = config.OCR_MODEL_PRECISION, output_dir: Path = config.OCR_MODEL_DIR) -> Path:
    precision = precision.upper()
    if precision not in OCR_0012_URLS:
        raise ValueError(f"unsupported precision {precision!r}; expected FP16 or FP32")
    model_dir = output_dir / "text-recognition-0012" / precision
    model_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "xml": model_dir / "text-recognition-0012.xml",
        "bin": model_dir / "text-recognition-0012.bin",
    }
    for suffix, path in paths.items():
        if path.exists() and path.stat().st_size > 0:
            print_kv(f"{suffix}_exists", path)
            continue
        print_kv(f"download_{suffix}", path)
        urllib.request.urlretrieve(OCR_0012_URLS[precision][suffix], path)
    return paths["xml"]


def decode_ctc_text_recognition_0012(output: np.ndarray) -> str:
    logits = np.asarray(output)
    if logits.ndim == 3 and logits.shape[1] == 1:
        logits = logits[:, 0, :]
    elif logits.ndim == 3 and logits.shape[0] == 1:
        logits = logits[0, :, :]
    elif logits.ndim != 2:
        logits = logits.reshape(-1, logits.shape[-1])

    blank_index = len(OCR_0012_CHARS) - 1
    result = []
    prev_index = None
    for index in np.argmax(logits, axis=-1).tolist():
        index = int(index)
        if index != blank_index and index != prev_index and 0 <= index < len(OCR_0012_CHARS):
            result.append(OCR_0012_CHARS[index])
        prev_index = index
    return "".join(result)


class OpenVinoOcrEngine:
    def __init__(self, model_xml: Path, device: str = config.OCR_OPENVINO_DEVICE) -> None:
        import openvino as ov  # type: ignore

        model_xml = Path(model_xml)
        if not model_xml.exists():
            raise FileNotFoundError(
                f"OpenVINO OCR model not found: {model_xml}. "
                "Run: python taxiboss.py download-ocr-model"
            )
        core = ov.Core()
        self.compiled = core.compile_model(str(model_xml), device)
        self.input = self.compiled.inputs[0]
        self.output = self.compiled.outputs[0]
        self.input_shape = tuple(int(dim) for dim in self.input.shape)
        self.input_layout = "NHWC" if self.input_shape == (1, 32, 120, 1) else "NCHW"
        self.device = device
        self.model_xml = model_xml

    def preprocess_text_recognition_0012(self, speed_rgb: np.ndarray, focus_digits: bool = False) -> np.ndarray:
        speed_rgb = np.asarray(speed_rgb, dtype=np.uint8)
        if focus_digits:
            speed_rgb = focus_speedometer_digits_for_ocr(speed_rgb, padding=4)
        gray = cv2.cvtColor(speed_rgb, cv2.COLOR_RGB2GRAY)
        if self.input_layout == "NHWC":
            resized = cv2.resize(gray, (120, 32), interpolation=cv2.INTER_CUBIC)
            return resized[None, :, :, None].astype(np.float32)
        if self.input_layout == "NCHW":
            resized = cv2.resize(gray, (120, 32), interpolation=cv2.INTER_CUBIC)
            return resized[None, None, :, :].astype(np.float32)
        raise ValueError(f"unsupported OCR model input shape: {self.input_shape}")

    def read(self, speed_rgb: np.ndarray) -> Tuple[Optional[float], str]:
        last_text = ""
        for focus_digits in (False, True):
            tensor = self.preprocess_text_recognition_0012(speed_rgb, focus_digits=focus_digits)
            result = self.compiled({self.input: tensor})[self.output]
            text = decode_ctc_text_recognition_0012(np.asarray(result))
            speed = parse_speed_text_for_cache(text)
            if speed is not None:
                return speed, text
            last_text = text
        return None, last_text

    def _read_many_once(
        self,
        speed_rgbs: List[np.ndarray],
        async_requests: int = config.OCR_ASYNC_REQUESTS,
        focus_digits: bool = False,
    ) -> List[Tuple[Optional[float], str]]:
        if not speed_rgbs:
            return []
        request_count = max(1, int(async_requests))
        if request_count == 1:
            results = []
            for speed_rgb in speed_rgbs:
                tensor = self.preprocess_text_recognition_0012(speed_rgb, focus_digits=focus_digits)
                result = self.compiled({self.input: tensor})[self.output]
                text = decode_ctc_text_recognition_0012(np.asarray(result))
                results.append((parse_speed_text_for_cache(text), text))
            return results

        requests = [self.compiled.create_infer_request() for _ in range(request_count)]
        results: List[Optional[Tuple[Optional[float], str]]] = [None] * len(speed_rgbs)
        in_flight: List[Tuple[int, int]] = []
        next_index = 0

        while next_index < len(speed_rgbs) or in_flight:
            while next_index < len(speed_rgbs) and len(in_flight) < request_count:
                request_id = next(
                    index
                    for index in range(request_count)
                    if all(active_request_id != index for active_request_id, _item_index in in_flight)
                )
                tensor = self.preprocess_text_recognition_0012(speed_rgbs[next_index], focus_digits=focus_digits)
                requests[request_id].start_async({self.input: tensor})
                in_flight.append((request_id, next_index))
                next_index += 1

            request_id, item_index = in_flight.pop(0)
            requests[request_id].wait()
            output = np.asarray(requests[request_id].get_output_tensor(0).data)
            text = decode_ctc_text_recognition_0012(output)
            results[item_index] = (parse_speed_text_for_cache(text), text)

        return [result if result is not None else (None, "") for result in results]

    def read_many(self, speed_rgbs: List[np.ndarray], async_requests: int = config.OCR_ASYNC_REQUESTS) -> List[Tuple[Optional[float], str]]:
        results = self._read_many_once(speed_rgbs, async_requests=async_requests, focus_digits=False)
        failed_indices = [index for index, (speed, _text) in enumerate(results) if speed is None]
        if not failed_indices:
            return results

        retry_crops = [speed_rgbs[index] for index in failed_indices]
        retry_results = self._read_many_once(retry_crops, async_requests=async_requests, focus_digits=True)
        for result_index, retry_result in zip(failed_indices, retry_results):
            retry_speed, _retry_text = retry_result
            if retry_speed is not None:
                results[result_index] = retry_result
        return results


def parse_speed_text_for_cache(text: str) -> Optional[float]:
    from vision_utils import parse_speed_text

    return parse_speed_text(text)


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


def jpeg_write_params(quality: int = config.COLLECTOR_JPEG_QUALITY) -> List[int]:
    quality = max(1, min(100, int(quality)))
    params = [
        cv2.IMWRITE_JPEG_QUALITY,
        quality,
        cv2.IMWRITE_JPEG_OPTIMIZE,
        1,
    ]
    if hasattr(cv2, "IMWRITE_JPEG_LUMA_QUALITY"):
        params.extend([cv2.IMWRITE_JPEG_LUMA_QUALITY, quality])
    if hasattr(cv2, "IMWRITE_JPEG_CHROMA_QUALITY"):
        params.extend([cv2.IMWRITE_JPEG_CHROMA_QUALITY, quality])
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR") and hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444"):
        params.extend([cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    return params


def save_rgb_jpeg(path: Path, rgb: np.ndarray, quality: int = config.COLLECTOR_JPEG_QUALITY) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), bgr, jpeg_write_params(quality))
    if not ok:
        raise IOError(f"failed to write screenshot: {path}")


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
                    extension = config.COLLECTOR_IMAGE_EXTENSION.lower()
                    if not extension.startswith("."):
                        extension = f".{extension}"
                    filename = f"frame_{saved_count:08d}{extension}"
                    relative_path = f"{config.COLLECTOR_SCREENSHOT_DIRNAME}/{filename}"
                    if extension in {".jpg", ".jpeg"}:
                        save_rgb_jpeg(image_dir / filename, rgb)
                    elif extension == ".png":
                        save_rgb_png(image_dir / filename, rgb)
                    else:
                        raise ValueError(f"unsupported collector image extension: {extension}")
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
    ocr_engine: str = "tesseract",
    ocr_device: str = config.OCR_OPENVINO_DEVICE,
    ocr_model_xml: Optional[Path] = None,
    fallback_ocr: str = "none",
) -> OcrRowResult:
    if use_opencl:
        configure_opencv_opencl(True)
    image_column = find_image_column(row)
    image_path = resolve_image_path(session_path, dataset_root, row[image_column])
    image_key = make_image_key(session_path, image_path, row[image_column])
    full_rgb = load_rgb_image(image_path)
    speed_crop = crop_roi_with_padding(full_rgb, config.SPEEDOMETER_ROI, padding=ocr_padding)
    if ocr_engine == "openvino":
        if ocr_model_xml is None:
            ocr_model_xml = resolve_ocr_model_xml()
        engine = OpenVinoOcrEngine(ocr_model_xml, device=ocr_device)
        speed, raw_text = engine.read(speed_crop)
        if speed is None and fallback_ocr == "tesseract":
            fallback_speed, fallback_text = ocr_speed_from_crop(speed_crop)
            if fallback_speed is not None:
                return OcrRowResult(row_index, image_key, str(image_path.resolve()), fallback_speed, f"openvino:{raw_text} | tesseract:{fallback_text}", "")
        return OcrRowResult(row_index, image_key, str(image_path.resolve()), speed, f"openvino:{raw_text}", "")

    speed, raw_text = ocr_speed_from_crop(speed_crop)
    return OcrRowResult(row_index, image_key, str(image_path.resolve()), speed, f"tesseract:{raw_text}", "")


def _ocr_cache_row_worker_from_task(task) -> OcrRowResult:
    (
        session_path,
        dataset_root,
        row_index,
        row,
        use_opencl,
        ocr_padding,
        ocr_engine,
        ocr_device,
        ocr_model_xml,
        fallback_ocr,
    ) = task
    try:
        return ocr_cache_row_worker(
            session_path,
            dataset_root,
            row_index,
            row,
            use_opencl,
            ocr_padding,
            ocr_engine,
            ocr_device,
            ocr_model_xml,
            fallback_ocr,
        )
    except Exception as exc:
        return OcrRowResult(row_index, f"row_{row_index}", "", None, "", f"{exc.__class__.__name__}: {exc}")


def load_ocr_crop_for_row_task(task) -> Tuple[Optional[Tuple[int, str, Path, np.ndarray]], Optional[OcrRowResult]]:
    session_path, dataset_root, row_index, row, ocr_padding = task
    try:
        image_column = find_image_column(row)
        image_path = resolve_image_path(session_path, dataset_root, row[image_column])
        image_key = make_image_key(session_path, image_path, row[image_column])
        speed_crop = crop_roi_with_padding(
            load_rgb_image(image_path),
            config.SPEEDOMETER_ROI,
            padding=ocr_padding,
        )
        return (row_index, image_key, image_path, speed_crop), None
    except Exception as exc:
        return None, OcrRowResult(row_index, f"row_{row_index}", "", None, "", f"{exc.__class__.__name__}: {exc}")


def run_ocr_rows(
    session,
    dataset_root: Path,
    rows: List[Dict[str, str]],
    workers: int = 1,
    use_opencl: bool = False,
    ocr_padding: int = 0,
    ocr_engine: str = "tesseract",
    ocr_device: str = config.OCR_OPENVINO_DEVICE,
    ocr_model_xml: Optional[Path] = None,
    fallback_ocr: str = "none",
    async_requests: int = config.OCR_ASYNC_REQUESTS,
    loader_workers: int = config.OCR_LOAD_WORKERS,
    ocr_batch_size: int = config.OCR_BATCH_SIZE,
) -> List[OcrRowResult]:
    if ocr_engine == "openvino":
        if ocr_model_xml is None:
            ocr_model_xml = resolve_ocr_model_xml()
        if use_opencl:
            configure_opencv_opencl(True)
        engine = OpenVinoOcrEngine(ocr_model_xml, device=ocr_device)
        results: List[OcrRowResult] = []
        pending: List[Tuple[int, str, Path, np.ndarray]] = []

        def flush_pending() -> None:
            if not pending:
                return
            crops = [item[3] for item in pending]
            predictions = engine.read_many(crops, async_requests=async_requests)
            for (row_index, image_key, image_path, speed_crop), (speed, raw_text) in zip(pending, predictions):
                if speed is None and fallback_ocr == "tesseract":
                    fallback_speed, fallback_text = ocr_speed_from_crop(speed_crop)
                    if fallback_speed is not None:
                        speed = fallback_speed
                    raw_text = f"openvino:{raw_text} | tesseract:{fallback_text}"
                else:
                    raw_text = f"openvino:{raw_text}"
                results.append(OcrRowResult(row_index, image_key, str(image_path.resolve()), speed, raw_text, ""))
            pending.clear()

        batch_limit = max(1, int(ocr_batch_size or 0))
        load_tasks = [
            (session.path, dataset_root, row_index, row, ocr_padding)
            for row_index, row in enumerate(rows)
        ]
        load_workers = max(1, int(loader_workers or 1))
        if load_workers <= 1:
            loaded_iter = map(load_ocr_crop_for_row_task, load_tasks)
            for loaded, error_result in loaded_iter:
                if error_result is not None:
                    results.append(error_result)
                    continue
                assert loaded is not None
                pending.append(loaded)
                if len(pending) >= batch_limit:
                    flush_pending()
        else:
            with ThreadPoolExecutor(max_workers=load_workers) as executor:
                for loaded, error_result in executor.map(load_ocr_crop_for_row_task, load_tasks):
                    if error_result is not None:
                        results.append(error_result)
                        continue
                    assert loaded is not None
                    pending.append(loaded)
                    if len(pending) >= batch_limit:
                        flush_pending()
        flush_pending()
        results.sort(key=lambda item: item.row_index)
        return results

    tasks = [
        (
            session.path,
            dataset_root,
            row_index,
            row,
            use_opencl,
            ocr_padding,
            ocr_engine,
            ocr_device,
            ocr_model_xml,
            fallback_ocr,
        )
        for row_index, row in enumerate(rows)
    ]
    if workers <= 1 or ocr_engine == "openvino":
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
    ocr_engine: str = "tesseract",
    ocr_device: str = config.OCR_OPENVINO_DEVICE,
    ocr_model_xml: Optional[Path] = None,
    fallback_ocr: str = "none",
    async_requests: int = config.OCR_ASYNC_REQUESTS,
    loader_workers: int = config.OCR_LOAD_WORKERS,
    ocr_batch_size: int = config.OCR_BATCH_SIZE,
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
        ocr_engine=ocr_engine,
        ocr_device=ocr_device,
        ocr_model_xml=ocr_model_xml,
        fallback_ocr=fallback_ocr,
        async_requests=async_requests,
        loader_workers=loader_workers,
        ocr_batch_size=ocr_batch_size,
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
        "ocr_engine": ocr_engine,
        "ocr_device": ocr_device if ocr_engine == "openvino" else "CPU",
        "ocr_model": str(ocr_model_xml) if ocr_model_xml is not None else "",
        "fallback_ocr": fallback_ocr,
        "ocr_async_requests": int(async_requests),
        "ocr_load_workers": int(loader_workers),
        "ocr_batch_size": int(ocr_batch_size),
        "samples": samples,
        "failures": failures,
        "ocr_fallbacks": ocr_fallbacks,
    }


def precompute_ocr(args: argparse.Namespace) -> None:
    use_opencl = bool(getattr(args, "opencv_opencl", False))
    workers_arg = int(getattr(args, "workers", 1) or 1)
    ocr_padding = max(0, int(getattr(args, "ocr_padding", 0) or 0))
    ocr_engine = str(getattr(args, "ocr_engine", config.OCR_ENGINE)).lower()
    ocr_device = str(getattr(args, "ocr_device", config.OCR_OPENVINO_DEVICE)).upper()
    fallback_ocr = str(getattr(args, "fallback_ocr", config.OCR_FALLBACK_ENGINE)).lower()
    ocr_async_requests = max(1, int(getattr(args, "ocr_async_requests", config.OCR_ASYNC_REQUESTS) or 1))
    ocr_load_workers = max(1, int(getattr(args, "ocr_load_workers", config.OCR_LOAD_WORKERS) or 1))
    ocr_batch_size = max(1, int(getattr(args, "ocr_batch_size", config.OCR_BATCH_SIZE) or 1))
    ocr_model_xml = (
        resolve_ocr_model_xml(
            model_name=str(getattr(args, "ocr_model", config.OCR_MODEL_NAME)),
            precision=str(getattr(args, "ocr_precision", config.OCR_MODEL_PRECISION)).upper(),
            model_xml=getattr(args, "ocr_model_xml", None),
        )
        if ocr_engine == "openvino"
        else None
    )
    opencl_status = configure_opencv_opencl(use_opencl)
    print_section("Precompute OCR")
    print_kv("dataset_root", args.dataset_root)
    print_kv("cache_name", args.cache_name)
    workers = 1 if ocr_engine == "openvino" else max(1, workers_arg)
    accel = describe_ocr_acceleration(use_opencl, workers, ocr_engine, ocr_device)
    print_kv("engine", ocr_engine)
    if ocr_engine == "openvino":
        print_kv("device", ocr_device)
        print_kv("model_xml", ocr_model_xml)
        print_kv("fallback_ocr", fallback_ocr)
        print_kv("ocr_async_requests", ocr_async_requests)
        print_kv("ocr_load_workers", ocr_load_workers)
        print_kv("ocr_batch_size", ocr_batch_size)
    else:
        print_kv("opencv", opencl_status)
    print_kv("ocr_engine", accel["ocr_engine"])
    print_kv("worker_type", accel["worker_type"])
    print_kv("gpu_note", accel["gpu_note"])
    available, tesseract_status = is_tesseract_available()
    needs_tesseract = ocr_engine == "tesseract" or fallback_ocr == "tesseract"
    if needs_tesseract and not available and not args.allow_missing_tesseract:
        raise SystemExit(
            "Tesseract OCR is not available, so precompute would write -1 speeds. "
            f"Status: {tesseract_status}. Install Tesseract OCR or use --allow-missing-tesseract intentionally."
        )
    if ocr_engine == "openvino" and (ocr_model_xml is None or not ocr_model_xml.exists()):
        if getattr(args, "download_missing_model", False):
            ocr_model_xml = download_text_recognition_0012(
                precision=str(getattr(args, "ocr_precision", config.OCR_MODEL_PRECISION)).upper(),
                output_dir=config.OCR_MODEL_DIR,
            )
        else:
            raise SystemExit(
                f"OpenVINO OCR model not found: {ocr_model_xml}. "
                "Run: python taxiboss.py download-ocr-model"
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
            ocr_engine=ocr_engine,
            ocr_device=ocr_device,
            ocr_model_xml=ocr_model_xml,
            fallback_ocr=fallback_ocr,
            async_requests=ocr_async_requests,
            loader_workers=ocr_load_workers,
            ocr_batch_size=ocr_batch_size,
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


def reocr_speed_for_image_mode_engine(
    image_path: Path,
    mode: str = "advanced",
    ocr_engine: str = "tesseract",
    ocr_device: str = config.OCR_OPENVINO_DEVICE,
    ocr_model_xml: Optional[Path] = None,
    fallback_ocr: str = "none",
) -> Tuple[Optional[float], str]:
    if ocr_engine == "tesseract":
        return reocr_speed_for_image_mode(image_path, mode=mode)

    if ocr_model_xml is None:
        ocr_model_xml = resolve_ocr_model_xml()
    engine = OpenVinoOcrEngine(ocr_model_xml, device=ocr_device)
    paddings = (0,) if mode == "basic" else ((0, 4, 8, 12) if mode == "advanced" else (0, 4, 8, 12, 16, 24))
    full_rgb = load_rgb_image(image_path)
    attempts = []
    for padding in paddings:
        speed_crop = crop_roi_with_padding(full_rgb, config.SPEEDOMETER_ROI, padding=padding)
        speed, raw_text = engine.read(speed_crop)
        attempts.append(f"openvino_pad={padding}:{raw_text}")
        if speed is not None:
            return speed, f"openvino_pad={padding}:{raw_text}"
        if fallback_ocr == "tesseract":
            fallback_speed, fallback_text = ocr_speed_from_crop(speed_crop)
            attempts.append(f"tesseract_pad={padding}:{fallback_text}")
            if fallback_speed is not None:
                return fallback_speed, f"openvino_pad={padding}:{raw_text} | tesseract_pad={padding}:{fallback_text}"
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
    ocr_engine: str = "tesseract",
    ocr_device: str = config.OCR_OPENVINO_DEVICE,
    ocr_model_xml: Optional[Path] = None,
    fallback_ocr: str = "none",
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
            strict_speed, raw_text = reocr_speed_for_image_mode_engine(
                image_path,
                mode=ocr_mode,
                ocr_engine=ocr_engine,
                ocr_device=ocr_device,
                ocr_model_xml=ocr_model_xml,
                fallback_ocr=fallback_ocr,
            )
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
    ocr_engine = str(getattr(args, "ocr_engine", "tesseract")).lower()
    ocr_device = str(getattr(args, "ocr_device", config.OCR_OPENVINO_DEVICE)).upper()
    fallback_ocr = str(getattr(args, "fallback_ocr", "none")).lower()
    ocr_model_xml = (
        resolve_ocr_model_xml(
            model_name=str(getattr(args, "ocr_model", config.OCR_MODEL_NAME)),
            precision=str(getattr(args, "ocr_precision", config.OCR_MODEL_PRECISION)).upper(),
            model_xml=getattr(args, "ocr_model_xml", None),
        )
        if ocr_engine == "openvino"
        else None
    )
    available, tesseract_status = is_tesseract_available()
    needs_tesseract = ocr_engine == "tesseract" or fallback_ocr == "tesseract"
    if needs_tesseract and not available:
        raise SystemExit(
            "Tesseract OCR is not available, so cache entries cannot be fixed. "
            f"Status: {tesseract_status}."
        )
    if ocr_engine == "openvino" and (ocr_model_xml is None or not ocr_model_xml.exists()):
        if getattr(args, "download_missing_model", False):
            ocr_model_xml = download_text_recognition_0012(
                precision=str(getattr(args, "ocr_precision", config.OCR_MODEL_PRECISION)).upper(),
                output_dir=config.OCR_MODEL_DIR,
            )
        else:
            raise SystemExit(
                f"OpenVINO OCR model not found: {ocr_model_xml}. "
                "Run: python taxiboss.py download-ocr-model"
            )

    total_fixed = 0
    total_targeted = 0
    all_failures: List[Dict[str, object]] = []
    print_section("Fix OCR Cache")
    print_kv("dataset_root", args.dataset_root)
    print_kv("cache_name", args.cache_name)
    print_kv("source", args.source)
    print_kv("ocr_mode", args.ocr_mode)
    print_kv("ocr_engine", ocr_engine)
    if ocr_engine == "openvino":
        print_kv("ocr_device", ocr_device)
        print_kv("ocr_model_xml", ocr_model_xml)
        print_kv("fallback_ocr", fallback_ocr)
    print_kv("dry_run", args.dry_run)
    for cache_path in iter_cache_paths(args.dataset_root, args.cache_name):
        summary = fix_cache_file(
            cache_path,
            args.dataset_root,
            source=args.source,
            dry_run=args.dry_run,
            backup=args.backup,
            ocr_mode=args.ocr_mode,
            ocr_engine=ocr_engine,
            ocr_device=ocr_device,
            ocr_model_xml=ocr_model_xml,
            fallback_ocr=fallback_ocr,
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


@dataclass(frozen=True)
class ImageMigrationSummary:
    session: str
    scanned: int
    converted: int
    already_jpeg: int
    csv_updates: int
    cache_updates: int
    removed_originals: int


def _image_ref_with_suffix(value: str, suffix: str = ".jpg") -> str:
    raw = value.strip().strip('"')
    if not raw:
        return value
    path = Path(raw)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        return raw
    return str(path.with_suffix(suffix))


def _replace_known_image_refs(value: object, replacements: Dict[str, str]) -> object:
    if not isinstance(value, str):
        return value
    if value in replacements:
        return replacements[value]
    normalized = value.replace("\\", "/")
    if normalized in replacements:
        return replacements[normalized]
    return value


def _migrate_cache_image_refs(cache_path: Path, replacements: Dict[str, str], dry_run: bool) -> int:
    if not cache_path.exists():
        return 0
    with cache_path.open("r", encoding="utf-8") as handle:
        cache = json.load(handle)

    updates = 0
    samples = cache.get("samples")
    if isinstance(samples, dict):
        migrated_samples: Dict[str, object] = {}
        for key, entry in samples.items():
            new_key = _replace_known_image_refs(key, replacements)
            if new_key != key:
                updates += 1
            if isinstance(entry, dict):
                migrated_entry = dict(entry)
                for field in ("image_key", "image_path"):
                    if field in migrated_entry:
                        migrated_value = _replace_known_image_refs(migrated_entry[field], replacements)
                        if migrated_value != migrated_entry[field]:
                            updates += 1
                            migrated_entry[field] = migrated_value
                entry = migrated_entry
            migrated_samples[str(new_key)] = entry
        cache["samples"] = migrated_samples

    fallbacks = cache.get("ocr_fallbacks")
    if isinstance(fallbacks, list):
        for fallback in fallbacks:
            if not isinstance(fallback, dict):
                continue
            for field in ("image_key", "image_path"):
                if field not in fallback:
                    continue
                migrated_value = _replace_known_image_refs(fallback[field], replacements)
                if migrated_value != fallback[field]:
                    updates += 1
                    fallback[field] = migrated_value

    if updates and not dry_run:
        with cache_path.open("w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return updates


def _write_jpeg_verified(source_path: Path, target_path: Path, quality: int) -> None:
    image_bgr = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"failed to read image: {source_path}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_name(f"{target_path.stem}.tmp{target_path.suffix}")
    ok = cv2.imwrite(str(temp_path), image_bgr, jpeg_write_params(quality))
    if not ok:
        raise IOError(f"failed to write jpeg: {temp_path}")
    verified = cv2.imread(str(temp_path), cv2.IMREAD_COLOR)
    if verified is None or verified.shape[:2] != image_bgr.shape[:2]:
        temp_path.unlink(missing_ok=True)
        raise IOError(f"jpeg verification failed: {temp_path}")
    temp_path.replace(target_path)


def migrate_dataset_images_to_jpeg(args: argparse.Namespace) -> None:
    print_section("Migrate Dataset Images To JPEG")
    print_kv("dataset_root", args.dataset_root)
    print_kv("quality", args.quality)
    print_kv("keep_originals", args.keep_originals)
    print_kv("dry_run", args.dry_run)

    summaries: List[ImageMigrationSummary] = []
    for session in discover_sessions(args.dataset_root):
        rows = read_csv_rows(session.csv_path)
        if not rows:
            summaries.append(ImageMigrationSummary(session.name, 0, 0, 0, 0, 0, 0))
            continue

        fieldnames = list(rows[0].keys())
        replacements: Dict[str, str] = {}
        converted = 0
        already_jpeg = 0
        csv_updates = 0
        removed_originals = 0

        for row in rows:
            image_column = find_image_column(row)
            original_value = row[image_column]
            image_path = resolve_image_path(session.path, args.dataset_root, original_value)
            suffix = image_path.suffix.lower()
            if suffix in {".jpg", ".jpeg"}:
                already_jpeg += 1
                continue

            target_path = image_path.with_suffix(".jpg")
            new_value = _image_ref_with_suffix(original_value, ".jpg")
            old_key = make_image_key(session.path, image_path, original_value)
            new_key = make_image_key(session.path, target_path, new_value)
            replacements[original_value] = new_value
            replacements[original_value.replace("\\", "/")] = new_value.replace("\\", "/")
            replacements[old_key] = new_key
            replacements[str(image_path.resolve())] = str(target_path.resolve())
            replacements[str(image_path.resolve()).replace("\\", "/")] = str(target_path.resolve()).replace("\\", "/")

            if row[image_column] != new_value:
                row[image_column] = new_value
                csv_updates += 1

            if not args.dry_run and not target_path.exists():
                _write_jpeg_verified(image_path, target_path, args.quality)
            converted += 1

            if not args.keep_originals and not args.dry_run and image_path.exists():
                image_path.unlink()
                removed_originals += 1

        cache_updates = _migrate_cache_image_refs(session.cache_path, replacements, args.dry_run)

        if csv_updates and not args.dry_run:
            with session.csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

        summary = ImageMigrationSummary(
            session=session.name,
            scanned=len(rows),
            converted=converted,
            already_jpeg=already_jpeg,
            csv_updates=csv_updates,
            cache_updates=cache_updates,
            removed_originals=removed_originals,
        )
        summaries.append(summary)
        print(
            f"  {session.name}: scanned={summary.scanned} converted={summary.converted} "
            f"already_jpeg={summary.already_jpeg} csv_updates={summary.csv_updates} "
            f"cache_updates={summary.cache_updates} removed_originals={summary.removed_originals}"
        )

    print_section("JPEG Migration Summary")
    print_kv("sessions", len(summaries))
    print_kv("scanned", sum(item.scanned for item in summaries))
    print_kv("converted", sum(item.converted for item in summaries))
    print_kv("already_jpeg", sum(item.already_jpeg for item in summaries))
    print_kv("csv_updates", sum(item.csv_updates for item in summaries))
    print_kv("cache_updates", sum(item.cache_updates for item in summaries))
    print_kv("removed_originals", sum(item.removed_originals for item in summaries))


def download_ocr_model(args: argparse.Namespace) -> None:
    print_section("Download OCR Model")
    print_kv("model", args.ocr_model)
    print_kv("precision", args.ocr_precision)
    if args.ocr_model != "text-recognition-0012":
        raise SystemExit(
            "Automatic download is currently implemented for text-recognition-0012 only. "
            "text-recognition-resnet-fc needs the Open Model Zoo PyTorch conversion path."
        )
    xml_path = download_text_recognition_0012(args.ocr_precision, config.OCR_MODEL_DIR)
    print_kv("model_xml", xml_path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():  # type: ignore[attr-defined]
        torch.xpu.manual_seed_all(seed)  # type: ignore[attr-defined]
    torch.use_deterministic_algorithms(False)


def get_torch_device(requested: str = "auto") -> torch.device:
    requested = requested.lower()
    if requested not in {"auto", "cpu", "xpu", "cuda"}:
        raise ValueError(f"unsupported train device {requested!r}")

    xpu_available = bool(hasattr(torch, "xpu") and torch.xpu.is_available())  # type: ignore[attr-defined]
    cuda_available = torch.cuda.is_available()
    if requested == "auto":
        if xpu_available:
            return torch.device("xpu")
        if cuda_available:
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "xpu" and not xpu_available:
        raise SystemExit(
            f"PyTorch XPU is not available in this environment. torch={torch.__version__}. "
            "Install an Intel XPU-enabled PyTorch build to train on Intel Arc."
        )
    if requested == "cuda" and not cuda_available:
        raise SystemExit(
            f"PyTorch CUDA is not available in this environment. torch={torch.__version__}."
        )
    return torch.device(requested)


def describe_torch_acceleration() -> Dict[str, object]:
    payload: Dict[str, object] = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": torch.cuda.device_count(),
        "xpu_available": False,
        "xpu_devices": 0,
    }
    if hasattr(torch, "xpu"):
        try:
            payload["xpu_available"] = torch.xpu.is_available()  # type: ignore[attr-defined]
            payload["xpu_devices"] = torch.xpu.device_count()  # type: ignore[attr-defined]
        except Exception as exc:
            payload["xpu_error"] = f"{exc.__class__.__name__}: {exc}"
    return payload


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
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def synchronize_torch_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device.type == "xpu" and hasattr(torch, "xpu"):
        try:
            torch.xpu.synchronize()  # type: ignore[attr-defined]
        except Exception:
            pass


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    epoch: int,
    total_epochs: int,
    log_interval: int,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    phase = "train" if training else "val"
    epoch_start = time.perf_counter()
    data_start = time.perf_counter()

    for step, batch in enumerate(loader):
        data_sec = time.perf_counter() - data_start
        step_start = time.perf_counter()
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
        loss_value = float(loss.detach().cpu().item())
        total_loss += loss_value * batch_size
        total_samples += batch_size
        should_log = step == 0 or (step + 1) % max(1, log_interval) == 0 or (step + 1) == len(loader)
        if should_log:
            synchronize_torch_device(device)
            elapsed = max(time.perf_counter() - epoch_start, 1e-9)
            step_sec = time.perf_counter() - step_start
            avg_loss = total_loss / max(total_samples, 1)
            print(
                f"{phase} epoch={epoch:03d}/{total_epochs:03d} "
                f"step={step + 1:04d}/{len(loader):04d} "
                f"samples={total_samples}/{len(loader.dataset)} "
                f"loss={avg_loss:.5f} "
                f"items/sec={total_samples / elapsed:.1f} "
                f"data_sec={data_sec:.3f} step_sec={step_sec:.3f}",
                flush=True,
            )
        data_start = time.perf_counter()
    return total_loss / max(total_samples, 1)


def make_loader(
    dataset: TaxiBossDataset,
    train: bool,
    use_weighted_sampler: bool,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
) -> DataLoader:
    sampler = make_weighted_sampler(dataset.samples) if train and use_weighted_sampler else None
    kwargs: Dict[str, object] = {
        "batch_size": max(1, int(batch_size)),
        "shuffle": train and sampler is None,
        "sampler": sampler,
        "num_workers": max(0, int(num_workers)),
        "pin_memory": False,
        "worker_init_fn": seed_worker,
    }
    if int(kwargs["num_workers"]) > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def train_model(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    device = get_torch_device(getattr(args, "device", "auto"))
    accel = describe_torch_acceleration()
    print_section("Train")
    print_kv("torch", accel["torch"])
    print_kv("device", device)
    print_kv("cuda_available", accel["cuda_available"])
    print_kv("xpu_available", accel["xpu_available"])
    print_kv("batch_size", args.batch_size)
    print_kv("num_workers", args.num_workers)
    print_kv("log_interval", args.log_interval)
    if device.type == "cpu":
        print_kv("acceleration_note", "training uses PyTorch CPU; OpenVINO is used for OCR/inference/export, not PyTorch training")
    elif device.type == "xpu":
        print_kv("acceleration_note", "XPU training can still show low GPU usage if PNG decode/OpenCV masks/DataLoader are the bottleneck")

    train_dataset, val_dataset, train_sessions, val_sessions = build_datasets(args.dataset_root, args.val_fraction, args.seed)
    print(f"Train sessions: {[session.name for session in train_sessions]}")
    print(f"Validation sessions: {[session.name for session in val_sessions]}")
    print(f"Train samples: {len(train_dataset)}, validation samples: {len(val_dataset) if val_dataset else 0}")

    train_loader = make_loader(
        train_dataset,
        train=True,
        use_weighted_sampler=args.weighted_sampler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    val_loader = (
        make_loader(
            val_dataset,
            train=False,
            use_weighted_sampler=False,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        if val_dataset
        else None
    )

    model = build_model().to(device)
    pos_weight = compute_pos_weight(train_dataset.samples).to(device)
    print(f"BCE pos_weight [W,A,S,D]: {pos_weight.detach().cpu().tolist()}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=config.WEIGHT_DECAY)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_metric = float("inf")
    best_path = args.output

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, epoch, args.epochs, args.log_interval)
        if val_loader is not None:
            val_loss = run_epoch(model, val_loader, criterion, None, device, epoch, args.epochs, args.log_interval)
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


def collect_benchmark_items(dataset_root: Path, limit: int, seed: int) -> List[Tuple[int, Path, str]]:
    sessions = discover_sessions(dataset_root)
    items: List[Tuple[int, Path, str]] = []
    for session in sessions:
        rows = read_csv_rows(session.csv_path)
        for row_index, row in enumerate(rows):
            try:
                image_column = find_image_column(row)
                image_path = resolve_image_path(session.path, dataset_root, row[image_column])
                image_key = f"{session.name}/{make_image_key(session.path, image_path, row[image_column])}"
                items.append((row_index, image_path, image_key))
            except Exception:
                continue
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[: max(1, int(limit))]


def load_benchmark_crops(items: List[Tuple[int, Path, str]], padding: int = 0) -> Tuple[List[np.ndarray], List[Dict[str, object]], float]:
    crops: List[np.ndarray] = []
    metadata: List[Dict[str, object]] = []
    start = time.perf_counter()
    for row_index, image_path, image_key in items:
        full_rgb = load_rgb_image(image_path)
        crop = crop_roi_with_padding(full_rgb, config.SPEEDOMETER_ROI, padding=padding)
        crops.append(crop)
        metadata.append({"row_index": row_index, "image_path": str(image_path.resolve()), "image_key": image_key})
    return crops, metadata, time.perf_counter() - start


def benchmark_openvino_ocr(
    device: str,
    crops: List[np.ndarray],
    model_xml: Path,
    async_requests: int,
) -> Dict[str, object]:
    compile_start = time.perf_counter()
    engine = OpenVinoOcrEngine(model_xml, device=device)
    compile_sec = time.perf_counter() - compile_start
    infer_start = time.perf_counter()
    predictions = engine.read_many(crops, async_requests=async_requests)
    infer_sec = time.perf_counter() - infer_start
    parsed = sum(1 for speed, _text in predictions if speed is not None)
    return {
        "engine": "openvino",
        "device": device,
        "compile_sec": compile_sec,
        "infer_sec": infer_sec,
        "total_sec": compile_sec + infer_sec,
        "items": len(crops),
        "items_per_sec": len(crops) / max(infer_sec, 1e-9),
        "parsed": parsed,
        "failed": len(crops) - parsed,
        "predictions": [{"speed": speed, "text": text} for speed, text in predictions],
    }


def benchmark_tesseract_ocr(crops: List[np.ndarray]) -> Dict[str, object]:
    start = time.perf_counter()
    predictions = [ocr_speed_from_crop(crop) for crop in crops]
    infer_sec = time.perf_counter() - start
    parsed = sum(1 for speed, _text in predictions if speed is not None)
    return {
        "engine": "tesseract",
        "device": "CPU",
        "compile_sec": 0.0,
        "infer_sec": infer_sec,
        "total_sec": infer_sec,
        "items": len(crops),
        "items_per_sec": len(crops) / max(infer_sec, 1e-9),
        "parsed": parsed,
        "failed": len(crops) - parsed,
        "predictions": [{"speed": speed, "text": text} for speed, text in predictions],
    }


def write_benchmark_outputs(
    output_dir: Path,
    metadata: List[Dict[str, object]],
    crops: List[np.ndarray],
    load_sec: float,
    results: List[Dict[str, object]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tesseract_result = next((result for result in results if result["engine"] == "tesseract" and result["device"] == "CPU"), None)
    if tesseract_result is not None:
        tesseract_predictions = list(tesseract_result["predictions"])
        for result in results:
            if result["engine"] != "openvino":
                continue
            compared = 0
            agree = 0
            disagreements = 0
            for prediction, tesseract_prediction in zip(result["predictions"], tesseract_predictions):
                speed = prediction["speed"]
                tesseract_speed = tesseract_prediction["speed"]
                if speed is None or tesseract_speed is None:
                    continue
                compared += 1
                if abs(float(speed) - float(tesseract_speed)) <= 0.5:
                    agree += 1
                else:
                    disagreements += 1
            result["agreement_with_tesseract"] = {
                "compared": compared,
                "agree": agree,
                "disagree": disagreements,
            }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "load_crop_sec": load_sec,
        "items": len(crops),
        "debug_artifacts": str((output_dir / "debug").resolve()),
        "results": [
            {key: value for key, value in result.items() if key != "predictions"}
            for result in results
        ],
    }
    with (output_dir / "benchmark_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    with (output_dir / "benchmark_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["engine", "device", "index", "image_key", "image_path", "speed", "text"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            for index, prediction in enumerate(result["predictions"]):
                row = dict(metadata[index])
                writer.writerow(
                    {
                        "engine": result["engine"],
                        "device": result["device"],
                        "index": index,
                        "image_key": row["image_key"],
                        "image_path": row["image_path"],
                        "speed": prediction["speed"],
                        "text": prediction["text"],
                    }
                )

    sample_dir = output_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for index, crop in enumerate(crops[: min(8, len(crops))]):
        cv2.imwrite(str(sample_dir / f"{index:03d}_speedometer_crop.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        focus = focus_speedometer_digits_for_ocr(crop, padding=4)
        cv2.imwrite(str(sample_dir / f"{index:03d}_openvino_focus.png"), cv2.cvtColor(focus, cv2.COLOR_RGB2BGR))
        for variant_name, variant_image in make_speedometer_ocr_variants(crop):
            cv2.imwrite(str(sample_dir / f"{index:03d}_{variant_name}.png"), variant_image)

    debug_root = output_dir / "debug"
    debug_root.mkdir(parents=True, exist_ok=True)
    for result in results:
        engine = str(result["engine"])
        device = str(result["device"])
        engine_dir = debug_root / f"{engine}_{device}".replace(" ", "_")
        engine_dir.mkdir(parents=True, exist_ok=True)

        with (engine_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            fieldnames = ["index", "image_key", "image_path", "speed", "text", "status"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for index, prediction in enumerate(result["predictions"]):
                row = dict(metadata[index])
                writer.writerow(
                    {
                        "index": index,
                        "image_key": row["image_key"],
                        "image_path": row["image_path"],
                        "speed": prediction["speed"],
                        "text": prediction["text"],
                        "status": "parsed" if prediction["speed"] is not None else "failed",
                    }
                )

        failures_dir = engine_dir / "failures"
        failures_dir.mkdir(parents=True, exist_ok=True)
        failure_count = 0
        for index, prediction in enumerate(result["predictions"]):
            if prediction["speed"] is not None:
                continue
            failure_count += 1
            if failure_count > 16:
                continue
            crop = crops[index]
            cv2.imwrite(str(failures_dir / f"{index:03d}_speedometer_crop.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            focus = focus_speedometer_digits_for_ocr(crop, padding=4)
            cv2.imwrite(str(failures_dir / f"{index:03d}_openvino_focus.png"), cv2.cvtColor(focus, cv2.COLOR_RGB2BGR))
            for variant_name, variant_image in make_speedometer_ocr_variants(crop):
                cv2.imwrite(str(failures_dir / f"{index:03d}_{variant_name}.png"), variant_image)

    if tesseract_result is not None:
        comparisons_dir = debug_root / "comparisons"
        comparisons_dir.mkdir(parents=True, exist_ok=True)
        tesseract_predictions = list(tesseract_result["predictions"])
        for result in results:
            if result["engine"] != "openvino":
                continue
            device = str(result["device"])
            with (comparisons_dir / f"openvino_{device}_vs_tesseract.csv").open("w", newline="", encoding="utf-8") as handle:
                fieldnames = [
                    "index",
                    "image_key",
                    "image_path",
                    "openvino_speed",
                    "openvino_text",
                    "tesseract_speed",
                    "tesseract_text",
                    "status",
                ]
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for index, (prediction, tesseract_prediction) in enumerate(zip(result["predictions"], tesseract_predictions)):
                    row = dict(metadata[index])
                    speed = prediction["speed"]
                    tesseract_speed = tesseract_prediction["speed"]
                    if speed is None or tesseract_speed is None:
                        status = "missing"
                    elif abs(float(speed) - float(tesseract_speed)) <= 0.5:
                        status = "agree"
                    else:
                        status = "disagree"
                    writer.writerow(
                        {
                            "index": index,
                            "image_key": row["image_key"],
                            "image_path": row["image_path"],
                            "openvino_speed": speed,
                            "openvino_text": prediction["text"],
                            "tesseract_speed": tesseract_speed,
                            "tesseract_text": tesseract_prediction["text"],
                            "status": status,
                        }
                    )


def benchmark_ocr(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)
    print_section("Benchmark OCR")
    print_kv("dataset_root", args.dataset_root)
    print_kv("limit", args.limit)
    print_kv("output_dir", output_dir)
    devices = [device.upper() for device in args.openvino_devices.split(",") if device.strip()]
    model_xml = resolve_ocr_model_xml(
        model_name=args.ocr_model,
        precision=args.ocr_precision,
        model_xml=args.ocr_model_xml,
    )
    if not model_xml.exists() and args.download_missing_model:
        model_xml = download_text_recognition_0012(args.ocr_precision, config.OCR_MODEL_DIR)

    items = collect_benchmark_items(args.dataset_root, args.limit, args.seed)
    crops, metadata, load_sec = load_benchmark_crops(items, padding=args.ocr_padding)
    print_kv("load_crop_sec", f"{load_sec:.4f}")

    results: List[Dict[str, object]] = []
    if args.include_openvino:
        for device in devices:
            try:
                result = benchmark_openvino_ocr(device, crops, model_xml, args.ocr_async_requests)
                results.append(result)
                print_kv(f"openvino_{device}", f"{result['items_per_sec']:.2f} items/sec parsed={result['parsed']}/{result['items']}")
            except Exception as exc:
                print_kv(f"openvino_{device}", f"failed: {exc}")
    if args.include_tesseract:
        result = benchmark_tesseract_ocr(crops)
        results.append(result)
        print_kv("tesseract_CPU", f"{result['items_per_sec']:.2f} items/sec parsed={result['parsed']}/{result['items']}")

    write_benchmark_outputs(output_dir, metadata, crops, load_sec, results)
    print_kv("summary", output_dir / "benchmark_summary.json")
    print_kv("predictions", output_dir / "benchmark_predictions.csv")
    print_kv("debug", output_dir / "debug")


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
    def __init__(
        self,
        ocr_engine: str = "tesseract",
        ocr_device: str = config.OCR_OPENVINO_DEVICE,
        ocr_model_xml: Optional[Path] = None,
        fallback_ocr: str = "none",
    ) -> None:
        self.ocr_engine_name = ocr_engine
        self.fallback_ocr = fallback_ocr
        self.openvino_engine = (
            OpenVinoOcrEngine(ocr_model_xml or resolve_ocr_model_xml(), device=ocr_device)
            if ocr_engine == "openvino"
            else None
        )
        self.tesseract_ocr = SpeedOcrFallback()
        self.last_read_at = 0.0
        self.last_speed = config.SPEED_MISSING_VALUE

    def read(self, now: float, speed_rgb: np.ndarray) -> float:
        if now - self.last_read_at >= config.SPEED_OCR_INTERVAL_SEC:
            if self.openvino_engine is not None:
                speed, _raw_text = self.openvino_engine.read(speed_rgb)
                if speed is None and self.fallback_ocr == "tesseract":
                    speed, _source = self.tesseract_ocr.read(speed_rgb)
                if speed is not None:
                    self.last_speed = float(speed)
            else:
                self.last_speed, _source = self.tesseract_ocr.read(speed_rgb)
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
    ocr_model_xml = (
        resolve_ocr_model_xml(
            model_name=args.ocr_model,
            precision=args.ocr_precision,
            model_xml=args.ocr_model_xml,
        )
        if args.ocr_engine == "openvino"
        else None
    )
    if args.ocr_engine == "openvino" and not ocr_model_xml.exists():
        raise SystemExit(f"OpenVINO OCR model not found: {ocr_model_xml}. Run: python taxiboss.py download-ocr-model")
    speed_reader = SpeedReader(
        ocr_engine=args.ocr_engine,
        ocr_device=args.ocr_device,
        ocr_model_xml=ocr_model_xml,
        fallback_ocr=args.fallback_ocr,
    )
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
    speed_openvino_focus = focus_speedometer_digits_for_ocr(speed_crop_rgb, padding=4)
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
        "speedometer_openvino_focus": output_dir / "speedometer_openvino_focus.png",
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
    assert cv2.imwrite(str(outputs["speedometer_openvino_focus"]), cv2.cvtColor(speed_openvino_focus, cv2.COLOR_RGB2BGR))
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
            "  python taxiboss.py benchmark-ocr --openvino-devices CPU,GPU,NPU\n"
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
        "--ocr-engine",
        choices=("openvino", "tesseract"),
        default=config.OCR_ENGINE,
        help="OCR backend for speedometer recognition",
    )
    precompute.add_argument(
        "--ocr-device",
        choices=("AUTO", "CPU", "GPU", "NPU"),
        default=config.OCR_OPENVINO_DEVICE,
        help="OpenVINO target device when --ocr-engine openvino",
    )
    precompute.add_argument(
        "--ocr-model",
        choices=("text-recognition-0012", "text-recognition-resnet-fc"),
        default=config.OCR_MODEL_NAME,
        help="OpenVINO OCR model family",
    )
    precompute.add_argument("--ocr-precision", choices=("FP16", "FP32"), default=config.OCR_MODEL_PRECISION)
    precompute.add_argument("--ocr-model-xml", type=Path, default=None, help="explicit OpenVINO OCR .xml model path")
    precompute.add_argument("--download-missing-model", action="store_true", help="download text-recognition-0012 if the default model is missing")
    precompute.add_argument("--fallback-ocr", choices=("none", "tesseract"), default=config.OCR_FALLBACK_ENGINE, help="fallback OCR engine when OpenVINO cannot parse a speed")
    precompute.add_argument(
        "--ocr-async-requests",
        type=int,
        default=config.OCR_ASYNC_REQUESTS,
        help="number of OpenVINO async infer requests for static-batch OCR; ignored by Tesseract",
    )
    precompute.add_argument(
        "--ocr-load-workers",
        type=int,
        default=config.OCR_LOAD_WORKERS,
        help="parallel image decode/crop workers feeding OpenVINO OCR; ignored by Tesseract",
    )
    precompute.add_argument(
        "--ocr-batch-size",
        type=int,
        default=config.OCR_BATCH_SIZE,
        help="number of speedometer crops queued per OpenVINO OCR burst",
    )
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

    download_ocr = subparsers.add_parser(
        "download-ocr-model",
        help="download the default OpenVINO OCR model",
        description=(
            "Download text-recognition-0012 FP16/FP32 OpenVINO IR files into artifacts/ocr_models. "
            "This is the lightweight model used by --ocr-engine openvino by default."
        ),
        formatter_class=HelpfulFormatter,
    )
    download_ocr.add_argument("--ocr-model", choices=("text-recognition-0012", "text-recognition-resnet-fc"), default=config.OCR_MODEL_NAME)
    download_ocr.add_argument("--ocr-precision", choices=("FP16", "FP32"), default=config.OCR_MODEL_PRECISION)
    download_ocr.set_defaults(func=download_ocr_model)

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
    fix.add_argument("--ocr-engine", choices=("openvino", "tesseract"), default="tesseract", help="OCR backend for cache repair")
    fix.add_argument("--ocr-device", choices=("AUTO", "CPU", "GPU", "NPU"), default=config.OCR_OPENVINO_DEVICE, help="OpenVINO target device when --ocr-engine openvino")
    fix.add_argument("--ocr-model", choices=("text-recognition-0012", "text-recognition-resnet-fc"), default=config.OCR_MODEL_NAME)
    fix.add_argument("--ocr-precision", choices=("FP16", "FP32"), default=config.OCR_MODEL_PRECISION)
    fix.add_argument("--ocr-model-xml", type=Path, default=None)
    fix.add_argument("--download-missing-model", action="store_true", help="download text-recognition-0012 if needed")
    fix.add_argument("--fallback-ocr", choices=("none", "tesseract"), default="none", help="fallback OCR engine when OpenVINO cannot parse a speed")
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

    migrate = subparsers.add_parser(
        "migrate-images-jpeg",
        help="convert dataset screenshots to lightweight JPEG files",
        description=(
            "Convert non-JPEG dataset images referenced by session CSV files to high-quality JPEG, "
            "then update CSV image_path values and session OCR cache keys."
        ),
        formatter_class=HelpfulFormatter,
    )
    migrate.add_argument("--dataset-root", type=Path, default=config.DATASET_ROOT, help="dataset root containing session folders")
    migrate.add_argument("--quality", type=int, default=config.COLLECTOR_JPEG_QUALITY, help="JPEG quality used for conversion")
    migrate.add_argument("--keep-originals", action="store_true", help="keep the original PNG/BMP/WebP files after verified JPEG conversion")
    migrate.add_argument("--dry-run", action="store_true", help="print the migration plan without writing files")
    migrate.set_defaults(func=migrate_dataset_images_to_jpeg)

    train = subparsers.add_parser("train", help="train the action model", formatter_class=HelpfulFormatter)
    train.add_argument("--dataset-root", type=Path, default=config.DATASET_ROOT, help="dataset root containing session folders")
    train.add_argument("--output", type=Path, default=config.CHECKPOINT_PATH, help="checkpoint path to write")
    train.add_argument("--epochs", type=int, default=config.NUM_EPOCHS, help="number of training epochs")
    train.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE, help="AdamW learning rate")
    train.add_argument("--val-fraction", type=float, default=config.VALIDATION_FRACTION, help="fraction of sessions used for validation")
    train.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="random seed for split and training")
    train.add_argument("--device", choices=("auto", "cpu", "xpu", "cuda"), default="auto", help="PyTorch training device; xpu requires an Intel XPU-enabled PyTorch build")
    train.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="training batch size; larger batches can keep XPU busier")
    train.add_argument("--num-workers", type=int, default=config.NUM_WORKERS, help="DataLoader worker processes for image decode/crop/preprocess")
    train.add_argument("--log-interval", type=int, default=config.LOG_INTERVAL, help="print batch progress every N steps")
    train.add_argument("--weighted-sampler", action="store_true", help="sample rare action combinations more often")
    train.set_defaults(func=train_model)

    export = subparsers.add_parser("export", help="export checkpoint to ONNX and OpenVINO IR", formatter_class=HelpfulFormatter)
    export.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH, help="trained PyTorch checkpoint to export")
    export.add_argument("--onnx", type=Path, default=config.ONNX_PATH, help="ONNX output path")
    export.add_argument("--openvino-dir", type=Path, default=config.OPENVINO_DIR, help="OpenVINO IR output directory")
    export.set_defaults(func=export_model)

    benchmark = subparsers.add_parser(
        "benchmark-ocr",
        help="benchmark OpenVINO OCR devices against Tesseract",
        description=(
            "Sample dataset images, crop SPEEDOMETER_ROI once, then compare OpenVINO OCR "
            "on CPU/GPU/NPU/AUTO and Tesseract. Writes JSON, CSV, and debug crop/mask images."
        ),
        formatter_class=HelpfulFormatter,
    )
    benchmark.add_argument("--dataset-root", type=Path, default=config.DATASET_ROOT, help="dataset root containing session folders")
    benchmark.add_argument("--limit", type=int, default=128, help="number of frames to sample")
    benchmark.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="random seed used to shuffle sampled frames")
    benchmark.add_argument("--output-dir", type=Path, default=config.ARTIFACT_DIR / "benchmark_ocr", help="benchmark artifact directory")
    benchmark.add_argument("--clean", action="store_true", help="delete output directory before writing a fresh benchmark")
    benchmark.add_argument("--include-openvino", action=argparse.BooleanOptionalAction, default=True, help="include or skip OpenVINO OCR runs")
    benchmark.add_argument("--include-tesseract", action=argparse.BooleanOptionalAction, default=True, help="include or skip Tesseract OCR run")
    benchmark.add_argument("--openvino-devices", type=str, default="CPU,GPU,NPU", help="comma-separated OpenVINO devices to test")
    benchmark.add_argument("--ocr-model", choices=("text-recognition-0012", "text-recognition-resnet-fc"), default=config.OCR_MODEL_NAME, help="OpenVINO OCR model family to benchmark")
    benchmark.add_argument("--ocr-precision", choices=("FP16", "FP32"), default=config.OCR_MODEL_PRECISION, help="OpenVINO IR precision for the OCR model")
    benchmark.add_argument("--ocr-model-xml", type=Path, default=None, help="explicit OpenVINO OCR .xml model path")
    benchmark.add_argument("--download-missing-model", action="store_true", help="download text-recognition-0012 if the default model is missing")
    benchmark.add_argument("--ocr-padding", type=int, default=0, help="expand SPEEDOMETER_ROI before benchmark OCR")
    benchmark.add_argument("--ocr-async-requests", type=int, default=config.OCR_ASYNC_REQUESTS, help="OpenVINO async infer requests per device")
    benchmark.set_defaults(func=benchmark_ocr)

    infer = subparsers.add_parser("infer", help="run real-time OpenVINO inference and keyboard control", formatter_class=HelpfulFormatter)
    infer.add_argument("--model-xml", type=Path, default=config.OPENVINO_DIR / "taxiboss_model.xml", help="OpenVINO .xml model path")
    infer.add_argument("--device", type=str, default="AUTO", help="OpenVINO device such as AUTO, CPU, GPU, or NPU")
    infer.add_argument("--monitor", type=int, default=1, help="mss monitor index used for screen capture")
    infer.add_argument("--fps-limit", type=float, default=config.INFERENCE_FPS_LIMIT, help="maximum inference loop FPS")
    infer.add_argument("--ocr-engine", choices=("openvino", "tesseract"), default=config.OCR_ENGINE, help="speedometer OCR backend")
    infer.add_argument("--ocr-device", choices=("AUTO", "CPU", "GPU", "NPU"), default=config.OCR_OPENVINO_DEVICE, help="OpenVINO OCR device")
    infer.add_argument("--ocr-model", choices=("text-recognition-0012", "text-recognition-resnet-fc"), default=config.OCR_MODEL_NAME)
    infer.add_argument("--ocr-precision", choices=("FP16", "FP32"), default=config.OCR_MODEL_PRECISION)
    infer.add_argument("--ocr-model-xml", type=Path, default=None)
    infer.add_argument("--fallback-ocr", choices=("none", "tesseract"), default=config.OCR_FALLBACK_ENGINE)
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
