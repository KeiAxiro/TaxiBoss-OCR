"""Configuration for the TaxiBoss autonomous driving pipeline.

Coordinates are stored as x1, y1, x2, y2 crops.  The implementation treats
x2/y2 as exclusive slice endpoints, which is the standard Python convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"


@dataclass(frozen=True)
class Roi:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


@dataclass(frozen=True)
class HsvRange:
    name: str
    lower: Tuple[int, int, int]
    upper: Tuple[int, int, int]


@dataclass(frozen=True)
class RgbHsvTolerance:
    name: str
    rgb: Tuple[int, int, int]
    hue_tol: int
    sat_tol: int
    val_tol: int


# Source-of-truth screen regions supplied from TaxiBoss screenshots.
MAIN_VIEW_ROI = Roi(x1=0, y1=622, x2=2880, y2=1800)
MINIMAP_ROI = Roi(x1=2412, y1=5, x2=2873, y2=468)

# SPEEDOMETER_ROI = Roi(x1=1347, y1=1696, x2=1549, y2=1759)
# ubah jadi
# 3. 1445 , 1711
# 4. 1372 , 1745
SPEEDOMETER_ROI = Roi(x1=1372, y1=1711, x2=1445, y2=1745)

# Static model input sizes, stored as (width, height) for OpenCV resize.
MAIN_VIEW_SIZE = (384, 160)
MINIMAP_SIZE = (160, 160)

ACTION_NAMES = ("W", "A", "S", "D")

# Mean/std are applied after converting RGB channels to [0, 1].  The mask
# channel is already [0, 1], so std=1 keeps it unchanged.
RGB_MASK_MEAN = (0.485, 0.456, 0.406, 0.0)
RGB_MASK_STD = (0.229, 0.224, 0.225, 1.0)

# Speed in Roblox TaxiBoss can vary by vehicle.  This is only a stable
# normalization scale, not a hard clamp for game physics.
SPEED_NORMALIZATION_MAX = 200.0
SPEED_MISSING_VALUE = -1.0
SPEED_OCR_INTERVAL_SEC = 0.20

# Minimap road colors from screenshots.  These are thresholded in HSV with
# tolerance so compression and monitor capture noise do not break masks.
MINIMAP_ROAD_COLORS = (
    RgbHsvTolerance("road", (0xF6, 0xE2, 0x6E), hue_tol=8, sat_tol=70, val_tol=70),
    RgbHsvTolerance("road_ahead", (0xF8, 0xF4, 0xDC), hue_tol=12, sat_tol=55, val_tol=55),
    RgbHsvTolerance("road_passed", (0xFC, 0xC4, 0x56), hue_tol=8, sat_tol=80, val_tol=70),
)

# Speedometer digit color from TaxiBoss screenshots: #FF636A.
SPEED_DIGIT_COLORS = (
    RgbHsvTolerance("speed_digit", (0xFF, 0x63, 0x6A), hue_tol=7, sat_tol=95, val_tol=80),
)

# Main-view assumptions: asphalt is mostly gray/low saturation, while route or
# lane hints are bright yellow/white.  These ranges are intentionally broad and
# are documented as tunable because Roblox lighting can shift with maps/weather.
MAIN_VIEW_HSV_RANGES = (
    HsvRange("asphalt_gray", lower=(0, 0, 30), upper=(179, 85, 190)),
    HsvRange("bright_lane_white", lower=(0, 0, 175), upper=(179, 70, 255)),
    HsvRange("yellow_route_hint", lower=(18, 55, 110), upper=(42, 255, 255)),
)

MASK_OPEN_KERNEL = 3
MASK_CLOSE_KERNEL = 5
MIN_MASK_AREA_PIXELS = 16

# Model/training defaults.  Keep these conservative: the model is meant to be
# fast and exportable, not a research benchmark.
BATCH_SIZE = 128
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
VALIDATION_FRACTION = 0.2
RANDOM_SEED = 1337
NUM_WORKERS = 16
LOG_INTERVAL = 5

MODEL_MAIN_SHAPE = (1, 4, MAIN_VIEW_SIZE[1], MAIN_VIEW_SIZE[0])
MODEL_MINIMAP_SHAPE = (1, 4, MINIMAP_SIZE[1], MINIMAP_SIZE[0])
MODEL_SPEED_SHAPE = (1, 1)

CHECKPOINT_PATH = ARTIFACT_DIR / "best_model.pt"
ONNX_PATH = ARTIFACT_DIR / "taxiboss_model.onnx"
OPENVINO_DIR = ARTIFACT_DIR / "openvino"
OCR_MODEL_DIR = ARTIFACT_DIR / "ocr_models"
OCR_MODEL_NAME = "text-recognition-0012"
OCR_MODEL_PRECISION = "FP16"
OCR_OPENVINO_DEVICE = "AUTO"
OCR_ENGINE = "openvino"
OCR_FALLBACK_ENGINE = "tesseract"
OCR_ASYNC_REQUESTS = 8
OCR_LOAD_WORKERS = 16
OCR_BATCH_SIZE = 128

# Inference thresholds and controls.
ACTION_THRESHOLD = 0.50
SMOOTHING_WINDOW = 3
INFERENCE_FPS_LIMIT = 30.0
KEY_HOLD_NAMES = ("w", "a", "s", "d")

UNSTUCK_BUTTON_X = 1411
UNSTUCK_BUTTON_Y = 1480
STUCK_SECONDS = 3.0
UNSTUCK_COOLDOWN_SECONDS = 5.0
STUCK_ZERO_SPEED = 0.1
STUCK_W_SPEED_THRESHOLD = 5.0

OCR_CACHE_FILENAME = "session_cache.json"
SUPPORTED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

# Data collection defaults.  Full screenshots are saved so the exact ROIs above
# can be changed or reprocessed later without recollecting data.
COLLECTOR_FPS = 15.0
COLLECTOR_START_DELAY_SECONDS = 3.0
COLLECTOR_STOP_KEY = "f8"
COLLECTOR_PAUSE_KEY = "f7"
COLLECTOR_SCREENSHOT_DIRNAME = "images"
COLLECTOR_LOG_FILENAME = "driving_log.csv"
COLLECTOR_METADATA_FILENAME = "metadata.json"
COLLECTOR_IMAGE_EXTENSION = ".jpg"
COLLECTOR_JPEG_QUALITY = 95
COLLECTOR_PNG_COMPRESSION = 3
