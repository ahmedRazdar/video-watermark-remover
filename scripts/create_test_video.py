#!/usr/bin/env python3
"""Generate a short sample video with a synthetic watermark for testing."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "test_assets"
VIDEO_PATH = OUT_DIR / "sample_with_watermark.mp4"

# Watermark rectangle (must match test run below)
WATERMARK = {"x": 420, "y": 280, "width": 180, "height": 48}
FPS = 24
DURATION_SEC = 2
WIDTH, HEIGHT = 640, 480


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(VIDEO_PATH), fourcc, FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        print("Failed to open VideoWriter", file=sys.stderr)
        return 1

    total_frames = FPS * DURATION_SEC
    for i in range(total_frames):
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        # Moving gradient background
        frame[:, :, 0] = (i * 8) % 256
        frame[:, :, 1] = 80
        frame[:, :, 2] = 160

        x, y, w, h = (
            WATERMARK["x"],
            WATERMARK["y"],
            WATERMARK["width"],
            WATERMARK["height"],
        )
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), -1)
        cv2.putText(
            frame,
            "WATERMARK",
            (x + 8, y + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 200),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)

    writer.release()
    print(f"Wrote silent video: {VIDEO_PATH}")

    # Add a sine-tone audio track via FFmpeg when available
    with_audio = OUT_DIR / "sample_with_watermark_audio.mp4"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(VIDEO_PATH),
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:duration={DURATION_SEC}",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                str(with_audio),
            ],
            check=True,
            capture_output=True,
        )
        VIDEO_PATH.unlink(missing_ok=True)
        with_audio.rename(VIDEO_PATH)
        print("Added test audio track with FFmpeg.")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("FFmpeg not available; sample is video-only.")

    print(
        f"Watermark box for tests: x={WATERMARK['x']} y={WATERMARK['y']} "
        f"width={WATERMARK['width']} height={WATERMARK['height']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
