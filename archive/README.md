# TaxiBoss Autonomous Driving Pipeline

This project is a realistic starter pipeline for a custom Roblox TaxiBoss driving environment. It reads three fixed screen regions, builds deterministic visual features, trains a lightweight multi-modal model, exports to ONNX/OpenVINO, and runs real-time inference with a conservative anti-stuck fallback.

The model predicts multi-label actions in this exact order:

```text
[W, A, S, D]
```

## Folder Structure

```text
.
├── config.py
├── 0_precompute_ocr.py
├── vision_utils.py
├── dataset_loader.py
├── model.py
├── train_model.py
├── export_openvino.py
├── inference.py
├── tests/
└── dataset/<session_name>/
    ├── driving_log.csv
    ├── session_cache.json
    └── images or screenshots
```

## Pipeline

`config.py` stores the exact ROIs, HSV thresholds, static input sizes, normalization constants, training defaults, and stuck-recovery thresholds.

`vision_utils.py` handles exact crops, HSV masks, morphology, image normalization, OCR parsing, speed fallback state, and label cleanup.

`dataset_loader.py` discovers sessions recursively under `dataset/`, parses CSV logs, keeps session boundaries intact, loads OCR cache speeds, cleans labels, and splits train/validation by session.

`model.py` defines a small OpenVINO-friendly network: one CNN branch for the main view, one CNN branch for the minimap, one linear branch for speed, then a classifier head producing raw logits for `[W, A, S, D]`.

## Screen Regions

The code uses these exact crops from the supplied screenshots:

```text
main_view:   x1=0,    y1=622,  x2=2880, y2=1800
minimap:     x1=2410, y1=5,    x2=2871, y2=463
speedometer: x1=1347, y1=1696, x2=1549, y2=1759
```

Python slicing treats `x2` and `y2` as exclusive endpoints. Screenshots/frames must be at least `2880x1800`.

## Preprocessing

Main view:

- Crop the exact main ROI.
- Resize to `384x160`.
- Build an HSV mask for asphalt and visible lane/route hints.
- Apply deterministic morphology cleanup.
- Combine normalized RGB plus mask into `[4, H, W]`.

Minimap:

- Crop the exact minimap ROI.
- Resize to `160x160`.
- Do not rotate or flip.
- Threshold the road colors `#F6E26E`, `#F8F4DC`, and `#FCC456` in HSV with tolerance.
- Combine normalized RGB plus mask into `[4, H, W]`.

Speed:

- Use OCR cache during training.
- Use live OCR with last-valid fallback during inference.
- Normalize by `SPEED_NORMALIZATION_MAX=200.0`.
- Missing speed is represented as `-1.0`.

## Dataset Format

Each session should contain a CSV log with an image path column and action columns:

```csv
image_path,W,A,S,D
images/frame_000001.png,1,0,0,1
```

Supported image column names include `image_path`, `image`, `frame`, `frame_path`, `filename`, `file`, and `screenshot`.

The loader never splits frames from the same session across train and validation.

## Label Cleanup

Labels are cleaned deterministically:

- If `W=1` and `S=1`, set `W=0` and keep `S=1`.
- If `A=1` and `D=1`, set both `A=0` and `D=0`.
- Missing, non-numeric, non-finite, or outside `[0, 1]` labels are dropped.

Horizontal flip augmentation is applied only to the main view, and swaps `A`/`D`. The minimap is never flipped, rotated, or spatially distorted beyond resizing.

## OCR Precomputation

Install `pytesseract` and the Tesseract OCR binary if you want real OCR values. If OCR is unavailable or fails, the script still writes deterministic fallback speeds.

```powershell
python 0_precompute_ocr.py --dataset-root .\dataset
```

Each session receives:

```text
dataset/<session_name>/session_cache.json
```

Fallback rule:

1. Use OCR speed if valid.
2. Else use the last valid speed in the same session.
3. Else use `-1.0`.

## Training

Training uses PyTorch, `BCEWithLogitsLoss`, fixed seeds, session-level validation split, and `torch.xpu` when available. CPU is used if XPU is unavailable.

```powershell
python train_model.py --dataset-root .\dataset --epochs 20
```

The best checkpoint is saved to:

```text
artifacts/best_model.pt
```

For severe imbalance, enable the optional multi-label weighted sampler:

```powershell
python train_model.py --weighted-sampler
```

The loss also uses simple `pos_weight` values computed from the training labels.

## Export to ONNX and OpenVINO

```powershell
python export_openvino.py --checkpoint .\artifacts\best_model.pt
```

Outputs:

```text
artifacts/taxiboss_model.onnx
artifacts/openvino/taxiboss_model.xml
artifacts/openvino/taxiboss_model.bin
```

The export uses static input shapes:

```text
main:    [1, 4, 160, 384]
minimap: [1, 4, 160, 160]
speed:   [1, 1]
```

## Real-Time Inference

Install OpenVINO runtime, `mss`, `opencv-python`, `numpy`, `pydirectinput`, and optional `pytesseract`.

```powershell
python inference.py --model-xml .\artifacts\openvino\taxiboss_model.xml --device AUTO
```

Useful device choices are `AUTO`, `GPU`, `NPU`, and `CPU`. Actual Intel Arc/NPU availability depends on your OpenVINO and driver installation.

Inference loop:

- Capture screen with `mss`.
- Crop main view, minimap, and speedometer.
- Apply the same preprocessing as training.
- Run OpenVINO inference.
- Smooth logits over a 3-frame rolling buffer.
- Apply sigmoid thresholding.
- Re-apply label validity rules.
- Press/release `W`, `A`, `S`, `D` with `pydirectinput`.

Stop with `Ctrl+C` in the terminal.

## Anti-Stuck Logic

The fallback is intentionally conservative. If speed stays at `0`, or `W` is pressed while speed stays below `5`, continuously for more than `3.0` seconds:

1. Release all keys.
2. Click the unstuck button at `x=1411, y=1480`.
3. Enter a `5.0` second cooldown.
4. Ignore stuck detection during cooldown.
5. Resume normal driving after cooldown.

This is meant to recover from deadlock, not spam the game UI.

## Assumptions and Limitations

- Full screenshots/frames are assumed to match the supplied `2880x1800` layout.
- ROI endpoints are treated as Python-exclusive `x2/y2` crop coordinates.
- Main-view HSV thresholds are broad engineering assumptions for asphalt and bright route/lane hints. Tune them in `config.py` if TaxiBoss lighting or UI skins differ.
- Minimap roads are assumed north-up and visually stable; the code never rotates or flips minimap data.
- OCR quality depends on local Tesseract installation and screenshot clarity. The pipeline degrades deterministically to last-valid speed or `-1.0`.
- The model is a practical baseline. It is intentionally small for latency and OpenVINO compatibility.

## Tests

Run:

```powershell
pytest
```

The tests create synthetic sessions and verify ROI cropping, HSV masks, label cleanup, dataset session boundaries, tensor shapes, and model output shape.
