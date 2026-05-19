"""Integration tests for the full removal pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from remover import (
    RemovalConfig,
    config_from_box,
    probe_video,
    remove_watermark,
    validate_input_video,
)

from tests.conftest import SAMPLE_WATERMARK_BOX


pytestmark = pytest.mark.integration


class TestPipeline:
    def test_probe_sample_video(self, sample_video_path: Path) -> None:
        info = probe_video(sample_video_path)
        assert info.width == 640
        assert info.height == 480
        assert info.frame_count > 0

    def test_validate_input_video(self, sample_video_path: Path) -> None:
        info = validate_input_video(sample_video_path)
        assert info.width == 640

    def test_remove_watermark_produces_output(
        self,
        sample_video_path: Path,
        output_video_path: Path,
        ffmpeg_available: bool,
    ) -> None:
        if not ffmpeg_available:
            pytest.skip("FFmpeg not on PATH")

        config = config_from_box(
            sample_video_path,
            output_video_path,
            SAMPLE_WATERMARK_BOX,
            inpaint_radius=4.0,
        )
        result = remove_watermark(config)

        assert output_video_path.is_file()
        assert output_video_path.stat().st_size > 0
        assert result.frames_processed > 0
        assert result.region_count == 1

    def test_remove_watermark_via_removal_config(
        self,
        sample_video_path: Path,
        output_video_path: Path,
        ffmpeg_available: bool,
    ) -> None:
        if not ffmpeg_available:
            pytest.skip("FFmpeg not on PATH")

        config = RemovalConfig(
            input_path=sample_video_path,
            output_path=output_video_path,
            boxes=[SAMPLE_WATERMARK_BOX],
            inpaint_radius=3.0,
        )
        result = remove_watermark(config)
        assert result.frames_processed > 0
        assert output_video_path.exists()
