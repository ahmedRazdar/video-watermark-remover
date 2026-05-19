#!/usr/bin/env python3
"""Quick automated smoke tests for the watermark remover."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from remover import (  # noqa: E402
    InvalidBoundingBoxError,
    NoRegionsError,
    UnsupportedFormatError,
    WatermarkBox,
    config_from_box,
    create_static_mask,
    read_video_frame,
    remove_watermark,
    validate_box,
    validate_boxes,
    validate_extension,
    validate_input_video,
)

SAMPLE = ROOT / "test_assets" / "sample_with_watermark.mp4"
OUTPUT = ROOT / "test_assets" / "sample_clean.mp4"
BOX = WatermarkBox(x=420, y=280, width=180, height=48)


def ok(msg: str) -> None:
    print(f"  [PASS] {msg}")


def run() -> int:
    print("=" * 50)
    print("Smoke tests")
    print("=" * 50)

    if not SAMPLE.is_file():
        print(f"  [SKIP] Sample missing: {SAMPLE}")
        print("         Run: python scripts/create_test_video.py")
        return 1

    if not shutil.which("ffmpeg"):
        print("  [SKIP] FFmpeg not on PATH — required for H.264 encoding tests.")
        return 1

    info = validate_input_video(SAMPLE)
    ok(f"Validated input ({info.width}x{info.height}, {info.frame_count} frames)")

    frame = read_video_frame(SAMPLE, 0)
    validate_boxes([BOX], info.width, info.height)
    ok("Static region validation")

    mask = create_static_mask(frame.shape, [BOX])
    assert mask.any(), "Static mask should cover the watermark"
    ok("Static mask covers watermark on frame 0")

    try:
        validate_box(WatermarkBox(0, 0, info.width + 1, 10), info.width, info.height)
    except InvalidBoundingBoxError:
        ok("Rejects out-of-bounds box")
    else:
        print("  [FAIL] Should reject out-of-bounds box")
        return 1

    try:
        validate_extension(SAMPLE.with_suffix(".xyz"))
    except UnsupportedFormatError:
        ok("Rejects unsupported extension")
    else:
        print("  [FAIL] Should reject .xyz extension")
        return 1

    try:
        validate_boxes([], info.width, info.height)
    except NoRegionsError:
        ok("Rejects empty region list")
    else:
        print("  [FAIL] Should reject empty regions")
        return 1

    config = config_from_box(SAMPLE, OUTPUT, BOX, inpaint_radius=4.0)
    result = remove_watermark(config)
    if not OUTPUT.is_file() or OUTPUT.stat().st_size == 0:
        print("  [FAIL] Output file missing or empty")
        return 1

    ok(
        f"Pipeline completed ({result.frames_processed} frames, "
        f"{result.region_count} region(s), audio_muxed={result.audio_muxed})"
    )

    print("=" * 50)
    print("All smoke tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
