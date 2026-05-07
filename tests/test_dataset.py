import csv
import json
from pathlib import Path

import cv2
import numpy as np

import config
from dataset_loader import (
    build_datasets,
    build_samples_for_session,
    discover_sessions,
    split_sessions,
)


def write_session(root: Path, name: str, speed: float, labels=(1, 1, 1, 1)) -> None:
    session = root / name
    images = session / "images"
    images.mkdir(parents=True)

    rgb = np.zeros((1800, 2880, 3), dtype=np.uint8)
    rgb[config.MAIN_VIEW_ROI.y1 : config.MAIN_VIEW_ROI.y2, config.MAIN_VIEW_ROI.x1 : config.MAIN_VIEW_ROI.x2] = 80
    rgb[config.MINIMAP_ROI.y1 + 40 : config.MINIMAP_ROI.y1 + 160, config.MINIMAP_ROI.x1 + 40 : config.MINIMAP_ROI.x1 + 160] = (
        0xF6,
        0xE2,
        0x6E,
    )
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(images / "frame_000.png"), bgr)

    with (session / "driving_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "W", "A", "S", "D"])
        writer.writerow(["images/frame_000.png", *labels])

    cache = {
        "version": 1,
        "samples": {
            "images/frame_000.png": {
                "speed": speed,
                "source": "ocr",
                "row_index": 0,
            }
        },
    }
    with (session / config.OCR_CACHE_FILENAME).open("w", encoding="utf-8") as handle:
        json.dump(cache, handle)


def test_discover_and_split_sessions_keep_boundaries(tmp_path):
    write_session(tmp_path, "session_a", 12.0)
    write_session(tmp_path, "session_b", 30.0)
    write_session(tmp_path, "session_c", 45.0)

    sessions = discover_sessions(tmp_path)
    train, val = split_sessions(sessions, val_fraction=0.34, seed=1)

    assert len(sessions) == 3
    assert set(session.name for session in train).isdisjoint(session.name for session in val)
    assert len(train) + len(val) == 3


def test_samples_clean_labels_and_use_cache_speed(tmp_path):
    write_session(tmp_path, "session_a", 42.0, labels=(1, 1, 1, 1))
    session = discover_sessions(tmp_path)[0]
    samples = build_samples_for_session(session, tmp_path)

    assert len(samples) == 1
    assert samples[0].labels == (0.0, 0.0, 1.0, 0.0)
    assert samples[0].speed == 42.0


def test_dataset_item_shapes(tmp_path):
    write_session(tmp_path, "session_a", 25.0, labels=(1, 0, 0, 0))
    write_session(tmp_path, "session_b", 10.0, labels=(0, 1, 0, 0))

    train_dataset, val_dataset, train_sessions, val_sessions = build_datasets(tmp_path, val_fraction=0.5, seed=3)
    item = train_dataset[0]

    assert item["main"].shape == (4, config.MAIN_VIEW_SIZE[1], config.MAIN_VIEW_SIZE[0])
    assert item["minimap"].shape == (4, config.MINIMAP_SIZE[1], config.MINIMAP_SIZE[0])
    assert item["speed"].shape == (1,)
    assert item["labels"].shape == (4,)
    assert set(s.name for s in train_sessions).isdisjoint(s.name for s in val_sessions)
    assert val_dataset is not None
