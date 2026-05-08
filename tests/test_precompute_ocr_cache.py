import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import config
import taxiboss


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROI_DEBUG_DIR = PROJECT_ROOT / "artifacts" / "roi_debug"


def write_one_image_session(root: Path, image_value: str = "images/frame_000.png") -> Path:
    session = root / "session_one"
    images = session / "images"
    images.mkdir(parents=True)

    rgb = np.zeros((1800, 2880, 3), dtype=np.uint8)
    rgb[
        config.SPEEDOMETER_ROI.y1 : config.SPEEDOMETER_ROI.y2,
        config.SPEEDOMETER_ROI.x1 : config.SPEEDOMETER_ROI.x2,
    ] = (10, 20, 30)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    assert cv2.imwrite(str(images / "frame_000.png"), bgr)

    with (session / "driving_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "W", "A", "S", "D"])
        writer.writerow([image_value, 1, 0, 0, 0])

    return session


def resolve_roi_debug_image() -> Path:
    image_value = (
        os.environ.get("TAXIBOSS_ROI_DEBUG_IMAGE")
        or os.environ.get("TAXIBOSS_OCR_TEST_IMAGE")
    )
    if image_value:
        image_path = Path(image_value)
        if not image_path.is_absolute():
            image_path = (PROJECT_ROOT / image_path).resolve()
        return image_path

    default_image = (
        PROJECT_ROOT
        / "dataset"
        / "session_20260507_173250"
        / "images"
        / "frame_00000030.png"
    )
    return default_image.resolve()


def write_speedometer_roi_debug_images(image_path: Path) -> dict[str, Path]:
    return taxiboss.write_speedometer_roi_debug_images(image_path, ROI_DEBUG_DIR)


def test_generate_speedometer_roi_debug_images():
    image_path = resolve_roi_debug_image()
    if not image_path.exists():
        pytest.skip(
            "set TAXIBOSS_ROI_DEBUG_IMAGE to one screenshot path for ROI preview generation"
        )

    outputs = write_speedometer_roi_debug_images(image_path)

    assert {
        "full_annotated",
        "main_view_crop",
        "main_view_resized",
        "main_view_mask",
        "minimap_crop",
        "minimap_resized",
        "minimap_mask",
        "speedometer_crop",
        "speedometer_zoom",
        "speedometer_threshold",
        "speedometer_ocr",
    }.issubset(outputs)
    for output_path in outputs.values():
        assert output_path.exists(), f"missing ROI debug output: {output_path}"
    payload = json.loads(outputs["speedometer_ocr"].read_text(encoding="utf-8"))
    assert payload["speed_digit_color"] == "#FF636A"
    assert payload["rois"]["speedometer"] == list(config.SPEEDOMETER_ROI.as_tuple())


def test_precompute_writes_one_image_cache_without_real_tesseract(tmp_path, monkeypatch):
    write_one_image_session(tmp_path)

    def fake_run_ocr_rows(session, dataset_root, rows, workers=1, use_opencl=False, ocr_padding=0, **kwargs):
        image_path = session.path / "images" / "frame_000.png"
        speed_rgb = taxiboss.crop_roi(taxiboss.load_rgb_image(image_path), config.SPEEDOMETER_ROI)
        assert speed_rgb.shape == (
            config.SPEEDOMETER_ROI.height,
            config.SPEEDOMETER_ROI.width,
            3,
        )
        assert np.all(speed_rgb[0, 0] == (10, 20, 30))
        return [
            taxiboss.OcrRowResult(
                row_index=0,
                image_key="images/frame_000.png",
                image_path=str(image_path.resolve()),
                speed=88.0,
                raw_text="88",
                error="",
            )
        ]

    monkeypatch.setattr(taxiboss, "run_ocr_rows", fake_run_ocr_rows)

    taxiboss.precompute_ocr(
        SimpleNamespace(
            dataset_root=tmp_path,
            cache_name=config.OCR_CACHE_FILENAME,
            allow_missing_tesseract=True,
            ocr_engine="tesseract",
            fallback_ocr="none",
        )
    )

    cache_path = tmp_path / "session_one" / config.OCR_CACHE_FILENAME
    cache = json.loads(cache_path.read_text(encoding="utf-8"))

    assert cache["version"] == 1
    assert cache["speedometer_roi"] == list(config.SPEEDOMETER_ROI.as_tuple())
    assert cache["speed_digit_color"] == "#FF636A"
    assert cache["failures"] == []
    assert cache["samples"]["images/frame_000.png"]["speed"] == 88.0
    assert cache["samples"]["images/frame_000.png"]["source"] == "ocr"
    assert cache["samples"]["images/frame_000.png"]["row_index"] == 0
    assert cache["samples"]["images/frame_000.png"]["ocr_raw_text"] == "88"


def test_precompute_records_fallback_image_path(tmp_path, monkeypatch, capsys):
    write_one_image_session(tmp_path)

    def fake_run_ocr_rows(session, dataset_root, rows, workers=1, use_opencl=False, ocr_padding=0, **kwargs):
        image_path = session.path / "images" / "frame_000.png"
        return [
            taxiboss.OcrRowResult(
                row_index=0,
                image_key="images/frame_000.png",
                image_path=str(image_path.resolve()),
                speed=None,
                raw_text="",
                error="",
            ),
            taxiboss.OcrRowResult(
                row_index=1,
                image_key="images/frame_000.png",
                image_path=str(image_path.resolve()),
                speed=None,
                raw_text="",
                error="",
            ),
        ]

    monkeypatch.setattr(taxiboss, "run_ocr_rows", fake_run_ocr_rows)
    # Seed the fallback by making the first row successful and the second fail.
    def fake_run_ocr_rows_with_prior(session, dataset_root, rows, workers=1, use_opencl=False, ocr_padding=0, **kwargs):
        image_path = session.path / "images" / "frame_000.png"
        return [
            taxiboss.OcrRowResult(0, "images/frame_000.png", str(image_path.resolve()), 77.0, "77", ""),
            taxiboss.OcrRowResult(1, "images/frame_000.png", str(image_path.resolve()), None, "", ""),
        ]

    monkeypatch.setattr(taxiboss, "run_ocr_rows", fake_run_ocr_rows_with_prior)
    taxiboss.precompute_ocr(
        SimpleNamespace(
            dataset_root=tmp_path,
            cache_name=config.OCR_CACHE_FILENAME,
            allow_missing_tesseract=True,
            ocr_engine="tesseract",
            fallback_ocr="none",
        )
    )

    cache_path = tmp_path / "session_one" / config.OCR_CACHE_FILENAME
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    output = capsys.readouterr().out

    assert cache["ocr_fallbacks"][0]["source"] == "fallback_prior"
    assert cache["ocr_fallbacks"][0]["image_path"].endswith("frame_000.png")
    assert "fallback row=1 source=fallback_prior" in output
    assert "frame_000.png" in output


def test_reset_cache_deletes_cache_and_backups(tmp_path):
    session = write_one_image_session(tmp_path)
    cache = session / config.OCR_CACHE_FILENAME
    backup = session / f"{config.OCR_CACHE_FILENAME}.bak"
    cache.write_text("{}", encoding="utf-8")
    backup.write_text("{}", encoding="utf-8")

    taxiboss.reset_cache(
        SimpleNamespace(
            dataset_root=tmp_path,
            cache_name=config.OCR_CACHE_FILENAME,
            keep_backups=False,
            dry_run=False,
        )
    )

    assert not cache.exists()
    assert not backup.exists()


def test_precompute_refuses_to_write_all_missing_speed_cache(tmp_path, monkeypatch):
    write_one_image_session(tmp_path)
    monkeypatch.setattr(
        taxiboss,
        "is_tesseract_available",
        lambda: (False, "tesseract_binary_not_found"),
    )

    with pytest.raises(SystemExit, match="Tesseract OCR is not available"):
        taxiboss.precompute_ocr(
            SimpleNamespace(
                dataset_root=tmp_path,
                cache_name=config.OCR_CACHE_FILENAME,
                allow_missing_tesseract=False,
                ocr_engine="tesseract",
                fallback_ocr="none",
            )
        )

    assert not (tmp_path / "session_one" / config.OCR_CACHE_FILENAME).exists()


def test_real_one_image_ocr_cache_smoke(tmp_path):
    image_value = os.environ.get("TAXIBOSS_OCR_TEST_IMAGE")
    if not image_value:
        pytest.skip("set TAXIBOSS_OCR_TEST_IMAGE to one screenshot path for ROI/OCR tuning")

    image_path = Path(image_value)
    if not image_path.is_absolute():
        image_path = (PROJECT_ROOT / image_path).resolve()
    if not image_path.exists():
        pytest.fail(f"TAXIBOSS_OCR_TEST_IMAGE does not exist: {image_path}")

    session_path = tmp_path / "session_one"
    session_path.mkdir()
    with (session_path / "driving_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "W", "A", "S", "D"])
        writer.writerow([str(image_path), 1, 0, 0, 0])

    taxiboss.precompute_ocr(
        SimpleNamespace(
            dataset_root=tmp_path,
            cache_name=config.OCR_CACHE_FILENAME,
            allow_missing_tesseract=False,
            ocr_engine="tesseract",
            fallback_ocr="none",
        )
    )

    cache_path = session_path / config.OCR_CACHE_FILENAME
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    entry = next(iter(cache["samples"].values()))
    expected_speed = os.environ.get("TAXIBOSS_OCR_EXPECTED_SPEED")

    assert entry["speed"] != config.SPEED_MISSING_VALUE, (
        f"speed is still missing for {image_path}; source={entry['source']!r}; "
        f"failures={cache['failures']}"
    )
    assert entry["source"] == "ocr"
    if expected_speed is not None:
        assert entry["speed"] == pytest.approx(float(expected_speed), abs=0.5)
