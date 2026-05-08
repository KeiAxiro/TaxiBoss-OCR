import numpy as np

import config
import vision_utils
from vision_utils import (
    clean_action_labels,
    crop_roi,
    focus_speedometer_digits_for_ocr,
    make_minimap_mask,
    ocr_speed_from_crop,
    parse_speed_text,
    preprocess_speedometer_for_ocr,
    preprocess_main_view,
    preprocess_minimap,
    swap_left_right_labels,
)


def test_crop_roi_exact_shape():
    image = np.zeros((1800, 2880, 3), dtype=np.uint8)
    crop = crop_roi(image, config.MINIMAP_ROI)
    assert crop.shape == (config.MINIMAP_ROI.height, config.MINIMAP_ROI.width, 3)


def test_minimap_mask_detects_source_colors():
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    image[20:60, 20:60] = (0xF6, 0xE2, 0x6E)
    image[70:110, 20:60] = (0xF8, 0xF4, 0xDC)
    image[20:60, 80:120] = (0xFC, 0xC4, 0x56)
    mask = make_minimap_mask(image)
    assert mask[40, 40] == 1
    assert mask[90, 40] == 1
    assert mask[40, 100] == 1


def test_preprocess_shapes_are_static():
    main = np.full((config.MAIN_VIEW_ROI.height, config.MAIN_VIEW_ROI.width, 3), 80, dtype=np.uint8)
    minimap = np.full((config.MINIMAP_ROI.height, config.MINIMAP_ROI.width, 3), 0, dtype=np.uint8)
    minimap[50:200, 50:200] = (0xF6, 0xE2, 0x6E)

    main_tensor = preprocess_main_view(main)
    minimap_tensor = preprocess_minimap(minimap)

    assert main_tensor.shape == (4, config.MAIN_VIEW_SIZE[1], config.MAIN_VIEW_SIZE[0])
    assert minimap_tensor.shape == (4, config.MINIMAP_SIZE[1], config.MINIMAP_SIZE[0])
    assert main_tensor.dtype == np.float32
    assert minimap_tensor.dtype == np.float32


def test_speedometer_ocr_preprocess_returns_binary_mask():
    crop = np.zeros((config.SPEEDOMETER_ROI.height, config.SPEEDOMETER_ROI.width, 3), dtype=np.uint8)
    crop[8:26, 25:48] = (0xFF, 0x63, 0x6A)

    processed = preprocess_speedometer_for_ocr(crop)

    assert processed.ndim == 2
    assert processed.dtype == np.uint8
    assert processed.shape[0] == (crop.shape[0] + 8) * 4
    assert processed.shape[1] == (crop.shape[1] + 16) * 4
    assert np.count_nonzero(processed) > 0


def test_speedometer_ocr_preprocess_ignores_unrelated_colors():
    crop = np.zeros((config.SPEEDOMETER_ROI.height, config.SPEEDOMETER_ROI.width, 3), dtype=np.uint8)
    crop[8:26, 25:48] = (0xF6, 0xE2, 0x6E)

    processed = preprocess_speedometer_for_ocr(crop)

    assert np.count_nonzero(processed) == 0


def test_openvino_digit_focus_crops_to_speed_color_bbox():
    crop = np.zeros((config.SPEEDOMETER_ROI.height, config.SPEEDOMETER_ROI.width, 3), dtype=np.uint8)
    crop[:, :8] = (255, 255, 255)
    crop[10:22, 30:42] = (0xFF, 0x63, 0x6A)

    focused = focus_speedometer_digits_for_ocr(crop, padding=2)

    assert focused.shape[0] < crop.shape[0]
    assert focused.shape[1] < crop.shape[1]
    assert np.count_nonzero(np.all(focused == (0xFF, 0x63, 0x6A), axis=2)) > 0
    assert not np.any(np.all(focused == (255, 255, 255), axis=2))


def test_parse_speed_text_prefers_dominant_numeric_token():
    assert parse_speed_text("gear 4 speed 128 kmh") == 128.0
    assert parse_speed_text("1o6") == 106.0
    assert parse_speed_text("d") == 0.0
    assert parse_speed_text("noise") is None
    assert parse_speed_text("9999") is None


def test_ocr_speed_from_crop_sends_preprocessed_mask_to_tesseract(monkeypatch):
    crop = np.zeros((config.SPEEDOMETER_ROI.height, config.SPEEDOMETER_ROI.width, 3), dtype=np.uint8)
    crop[8:26, 25:48] = (0xFF, 0x63, 0x6A)

    class FakePytesseract:
        def image_to_string(self, image, config):
            assert image.ndim == 2
            assert image.dtype == np.uint8
            assert np.count_nonzero(image) > 0
            assert "tessedit_char_whitelist=0123456789" in config
            return "128"

    monkeypatch.setattr(
        vision_utils,
        "configure_tesseract_cmd",
        lambda: (FakePytesseract(), "fake_tesseract"),
    )

    speed, raw_text = ocr_speed_from_crop(crop)

    assert speed == 128.0
    assert raw_text == "128"


def test_label_cleaning_and_flip_swap():
    cleaned, keep, reason = clean_action_labels([1, 1, 1, 1])
    assert keep is True
    assert reason == "w_s_conflict_kept_s,a_d_conflict_neutral"
    assert cleaned.tolist() == [0.0, 0.0, 1.0, 0.0]

    swapped = swap_left_right_labels([1, 1, 0, 0])
    assert swapped.tolist() == [1.0, 0.0, 0.0, 1.0]
