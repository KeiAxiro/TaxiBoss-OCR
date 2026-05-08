from pathlib import Path

import numpy as np

import taxiboss


def test_cli_exposes_one_main_entrypoint_for_all_workflows():
    parser = taxiboss.build_parser()

    commands = parser._subparsers._group_actions[0].choices

    assert {
        "collect",
        "precompute-ocr",
        "download-ocr-model",
        "fix-ocr-cache",
        "reset-cache",
        "train",
        "export",
        "benchmark-ocr",
        "infer",
        "debug-roi",
        "audit",
    }.issubset(commands)


def test_cli_parses_debug_roi_command():
    parser = taxiboss.build_parser()

    args = parser.parse_args(["debug-roi", "example.png", "--output-dir", "out"])

    assert args.image == Path("example.png")
    assert args.output_dir == Path("out")
    assert args.func is taxiboss.debug_roi


def test_cli_help_is_informative():
    parser = taxiboss.build_parser()

    help_text = parser.format_help()

    assert "Examples:" in help_text
    assert "reset-cache --dry-run" in help_text
    assert "debug-roi" in help_text


def test_reset_cache_parser_defaults_to_deleting_backups():
    parser = taxiboss.build_parser()

    args = parser.parse_args(["reset-cache", "--dry-run"])

    assert args.keep_backups is False
    assert args.dry_run is True
    assert args.func is taxiboss.reset_cache


def test_precompute_parser_has_parallel_ocr_options():
    parser = taxiboss.build_parser()

    args = parser.parse_args([
        "precompute-ocr",
        "--ocr-engine",
        "openvino",
        "--ocr-device",
        "GPU",
        "--fallback-ocr",
        "tesseract",
        "--ocr-async-requests",
        "16",
        "--ocr-load-workers",
        "6",
        "--ocr-batch-size",
        "64",
        "--workers",
        "2",
        "--opencv-opencl",
        "--ocr-padding",
        "8",
    ])

    assert args.ocr_engine == "openvino"
    assert args.ocr_device == "GPU"
    assert args.fallback_ocr == "tesseract"
    assert args.ocr_async_requests == 16
    assert args.ocr_load_workers == 6
    assert args.ocr_batch_size == 64
    assert args.workers == 2
    assert args.opencv_opencl is True
    assert args.ocr_padding == 8
    assert args.func is taxiboss.precompute_ocr


def test_ocr_acceleration_description_is_honest_about_gpu():
    description = taxiboss.describe_ocr_acceleration(
        use_opencl=True,
        workers=20,
        engine="tesseract",
        device="CPU",
    )

    assert description["ocr_engine"] == "Tesseract CPU"
    assert description["worker_type"] == "CPU process"
    assert "Tesseract digit recognition remains CPU-bound" in description["gpu_note"]


def test_fix_ocr_cache_parser_exposes_advanced_modes():
    parser = taxiboss.build_parser()

    args = parser.parse_args([
        "fix-ocr-cache",
        "--ocr-mode",
        "exhaustive",
        "--ocr-engine",
        "openvino",
        "--ocr-device",
        "NPU",
        "--fallback-ocr",
        "tesseract",
        "--dry-run",
    ])

    assert args.ocr_mode == "exhaustive"
    assert args.ocr_engine == "openvino"
    assert args.ocr_device == "NPU"
    assert args.fallback_ocr == "tesseract"
    assert args.dry_run is True
    assert args.func is taxiboss.fix_ocr_cache


def test_infer_parser_exposes_openvino_ocr_options():
    parser = taxiboss.build_parser()

    args = parser.parse_args(["infer", "--ocr-engine", "openvino", "--ocr-device", "GPU", "--fallback-ocr", "tesseract"])

    assert args.ocr_engine == "openvino"
    assert args.ocr_device == "GPU"
    assert args.fallback_ocr == "tesseract"
    assert args.func is taxiboss.run_inference


def test_benchmark_ocr_parser_exposes_devices_and_output():
    parser = taxiboss.build_parser()

    args = parser.parse_args([
        "benchmark-ocr",
        "--limit",
        "8",
        "--openvino-devices",
        "CPU,NPU",
        "--no-include-tesseract",
        "--output-dir",
        "bench",
    ])

    assert args.limit == 8
    assert args.openvino_devices == "CPU,NPU"
    assert args.include_tesseract is False
    assert args.output_dir == Path("bench")
    assert args.func is taxiboss.benchmark_ocr


def test_train_parser_exposes_torch_device():
    parser = taxiboss.build_parser()

    args = parser.parse_args([
        "train",
        "--device",
        "xpu",
        "--batch-size",
        "64",
        "--num-workers",
        "4",
        "--log-interval",
        "2",
    ])

    assert args.device == "xpu"
    assert args.batch_size == 64
    assert args.num_workers == 4
    assert args.log_interval == 2
    assert args.func is taxiboss.train_model


def test_get_torch_device_auto_falls_back_to_cpu_without_accelerator(monkeypatch):
    monkeypatch.setattr(taxiboss.torch.cuda, "is_available", lambda: False)

    class FakeXpu:
        @staticmethod
        def is_available():
            return False

    monkeypatch.setattr(taxiboss.torch, "xpu", FakeXpu, raising=False)

    assert str(taxiboss.get_torch_device("auto")) == "cpu"


def test_ctc_decoder_removes_repeats_and_blank():
    logits = np.zeros((4, 1, len(taxiboss.OCR_0012_CHARS)), dtype=np.float32)
    logits[0, 0, 1] = 5.0
    logits[1, 0, 1] = 5.0
    logits[2, 0, len(taxiboss.OCR_0012_CHARS) - 1] = 5.0
    logits[3, 0, 8] = 5.0

    assert taxiboss.decode_ctc_text_recognition_0012(logits) == "18"
