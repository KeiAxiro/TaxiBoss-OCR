from pathlib import Path

import taxiboss


def test_cli_exposes_one_main_entrypoint_for_all_workflows():
    parser = taxiboss.build_parser()

    commands = parser._subparsers._group_actions[0].choices

    assert {
        "collect",
        "precompute-ocr",
        "fix-ocr-cache",
        "reset-cache",
        "train",
        "export",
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

    args = parser.parse_args(["precompute-ocr", "--workers", "2", "--opencv-opencl", "--ocr-padding", "8"])

    assert args.workers == 2
    assert args.opencv_opencl is True
    assert args.ocr_padding == 8
    assert args.func is taxiboss.precompute_ocr


def test_ocr_acceleration_description_is_honest_about_gpu():
    description = taxiboss.describe_ocr_acceleration(use_opencl=True, workers=20)

    assert description["ocr_engine"] == "Tesseract CPU"
    assert description["worker_type"] == "CPU process"
    assert "Tesseract digit recognition remains CPU-bound" in description["gpu_note"]


def test_fix_ocr_cache_parser_exposes_advanced_modes():
    parser = taxiboss.build_parser()

    args = parser.parse_args(["fix-ocr-cache", "--ocr-mode", "exhaustive", "--dry-run"])

    assert args.ocr_mode == "exhaustive"
    assert args.dry_run is True
    assert args.func is taxiboss.fix_ocr_cache
