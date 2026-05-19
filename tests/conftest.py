"""Shared pytest fixtures."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from remover import WatermarkBox

# Matches scripts/create_test_video.py
SAMPLE_WATERMARK_BOX = WatermarkBox(x=420, y=280, width=180, height=48)
SAMPLE_FPS = 24
SAMPLE_DURATION_SEC = 2
SAMPLE_WIDTH = 640
SAMPLE_HEIGHT = 480


def _write_sample_video(path: Path, with_audio: bool = True) -> None:
    """Generate a short MP4 with a static watermark rectangle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, SAMPLE_FPS, (SAMPLE_WIDTH, SAMPLE_HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create test video writer: {path}")

    box = SAMPLE_WATERMARK_BOX
    for i in range(SAMPLE_FPS * SAMPLE_DURATION_SEC):
        frame = np.zeros((SAMPLE_HEIGHT, SAMPLE_WIDTH, 3), dtype=np.uint8)
        frame[:, :, 0] = (i * 8) % 256
        frame[:, :, 1] = 80
        frame[:, :, 2] = 160
        cv2.rectangle(
            frame,
            (box.x, box.y),
            (box.x + box.width, box.y + box.height),
            (255, 255, 255),
            -1,
        )
        writer.write(frame)
    writer.release()

    if with_audio and shutil.which("ffmpeg"):
        with_audio_path = path.with_suffix(".audio.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(path),
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:duration={SAMPLE_DURATION_SEC}",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                str(with_audio_path),
            ],
            check=True,
            capture_output=True,
        )
        path.unlink(missing_ok=True)
        with_audio_path.rename(path)


@pytest.fixture(scope="session")
def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


@pytest.fixture(scope="session")
def sample_video_path(tmp_path_factory, ffmpeg_available) -> Path:
    """Session-scoped sample video for integration tests."""
    video = tmp_path_factory.mktemp("videos") / "sample_with_watermark.mp4"
    _write_sample_video(video, with_audio=ffmpeg_available)
    return video


@pytest.fixture
def output_video_path(tmp_path) -> Path:
    return tmp_path / "output.mp4"
