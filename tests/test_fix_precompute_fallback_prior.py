import csv
import json
from pathlib import Path

import cv2
import numpy as np

import config
import taxiboss


def write_image(path: Path, color=(20, 30, 40)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.zeros((1800, 2880, 3), dtype=np.uint8)
    rgb[
        config.SPEEDOMETER_ROI.y1 : config.SPEEDOMETER_ROI.y2,
        config.SPEEDOMETER_ROI.x1 : config.SPEEDOMETER_ROI.x2,
    ] = color
    assert cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def write_session(root: Path) -> Path:
    session = root / "session_one"
    write_image(session / "images" / "frame_000.png")
    write_image(session / "images" / "frame_001.png", color=(50, 60, 70))

    with (session / "driving_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "W", "A", "S", "D"])
        writer.writerow(["images/frame_000.png", 1, 0, 0, 0])
        writer.writerow(["images/frame_001.png", 1, 0, 0, 0])
    return session


def test_fix_cache_file_reocr_updates_fallback_prior_entry(tmp_path, monkeypatch):
    session = write_session(tmp_path)
    cache_path = session / config.OCR_CACHE_FILENAME
    cache_path.write_text(
        json.dumps(
            {
                "version": 1,
                "csv_path": "driving_log.csv",
                "samples": {
                    "images/frame_000.png": {
                        "speed": 12.0,
                        "source": "ocr",
                        "row_index": 0,
                    },
                    "images/frame_001.png": {
                        "speed": 12.0,
                        "source": "fallback_prior",
                        "row_index": 1,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    seen_paths = []

    def fake_reocr(image_path):
        seen_paths.append(image_path)
        return 88.0, "88"

    monkeypatch.setattr(taxiboss, "reocr_speed_for_image_mode_engine", lambda image_path, **kwargs: fake_reocr(image_path))

    summary = taxiboss.fix_cache_file(cache_path, tmp_path)
    cache = json.loads(cache_path.read_text(encoding="utf-8"))

    assert summary.targeted == 1
    assert summary.fixed == 1
    assert summary.written is True
    assert seen_paths == [(session / "images" / "frame_001.png").resolve()]
    assert cache["samples"]["images/frame_000.png"]["source"] == "ocr"
    fixed = cache["samples"]["images/frame_001.png"]
    assert fixed["speed"] == 88.0
    assert fixed["source"] == "ocr"
    assert fixed["recomputed_from_source"] == "fallback_prior"
    assert fixed["recomputed_from_speed"] == 12.0


def test_fix_cache_file_can_resolve_frame_from_row_index(tmp_path, monkeypatch):
    session = write_session(tmp_path)
    cache_path = session / config.OCR_CACHE_FILENAME
    cache_path.write_text(
        json.dumps(
            {
                "version": 1,
                "csv_path": "driving_log.csv",
                "samples": {
                    "row_1": {
                        "speed": 22.0,
                        "source": "fallback_prior",
                        "row_index": 1,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    def fake_reocr(image_path):
        assert image_path == (session / "images" / "frame_001.png").resolve()
        return 91.0, "91"

    monkeypatch.setattr(taxiboss, "reocr_speed_for_image_mode_engine", lambda image_path, **kwargs: fake_reocr(image_path))

    summary = taxiboss.fix_cache_file(cache_path, tmp_path)
    cache = json.loads(cache_path.read_text(encoding="utf-8"))

    assert summary.fixed == 1
    assert cache["samples"]["row_1"]["speed"] == 91.0
    assert cache["samples"]["row_1"]["source"] == "ocr"


def test_fix_cache_file_failure_details_include_image_path(tmp_path, monkeypatch):
    session = write_session(tmp_path)
    cache_path = session / config.OCR_CACHE_FILENAME
    cache_path.write_text(
        json.dumps(
            {
                "version": 1,
                "csv_path": "driving_log.csv",
                "samples": {
                    "images/frame_001.png": {
                        "speed": 12.0,
                        "source": "fallback_prior",
                        "row_index": 1,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(taxiboss, "reocr_speed_for_image_mode_engine", lambda image_path, **kwargs: (None, ""))

    summary = taxiboss.fix_cache_file(cache_path, tmp_path)

    assert summary.fixed == 0
    assert summary.failures == 1
    assert summary.failure_details[0]["image_path"].endswith("frame_001.png")


def test_choose_recomputed_speed_repairs_extra_leading_digit():
    speed, source = taxiboss.choose_recomputed_speed(None, "1254")

    assert speed == 254.0
    assert source == "ocr_digit_repair"


def test_choose_recomputed_speed_repairs_decimal_artifact():
    speed, source = taxiboss.choose_recomputed_speed(1.236, "1.236")

    assert speed == 236.0
    assert source == "ocr_digit_repair"
