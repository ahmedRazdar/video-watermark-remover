"""Unit tests for validation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import remover
from remover import (
    WatermarkBox,
    composite_inpaint,
    create_static_mask,
    inpaint_frame,
    prepare_processing_masks,
    sharpen_regions,
    validate_box,
    validate_boxes,
    validate_extension,
)

from tests.conftest import SAMPLE_HEIGHT, SAMPLE_WATERMARK_BOX, SAMPLE_WIDTH


class TestValidateExtension:
    def test_rejects_unknown_extension(self, tmp_path: Path) -> None:
        bad = tmp_path / "file.xyz"
        bad.write_bytes(b"data")
        with pytest.raises(remover.UnsupportedFormatError):
            validate_extension(bad)

    def test_accepts_mp4(self, tmp_path: Path) -> None:
        ok = tmp_path / "file.mp4"
        ok.write_bytes(b"data")
        validate_extension(ok)


class TestValidateBox:
    def test_valid_box(self) -> None:
        validate_box(SAMPLE_WATERMARK_BOX, SAMPLE_WIDTH, SAMPLE_HEIGHT)

    def test_rejects_negative_origin(self) -> None:
        box = WatermarkBox(x=-1, y=0, width=10, height=10)
        with pytest.raises(remover.InvalidBoundingBoxError):
            validate_box(box, SAMPLE_WIDTH, SAMPLE_HEIGHT)

    def test_rejects_box_outside_frame(self) -> None:
        box = WatermarkBox(x=0, y=0, width=SAMPLE_WIDTH + 1, height=10)
        with pytest.raises(remover.InvalidBoundingBoxError):
            validate_box(box, SAMPLE_WIDTH, SAMPLE_HEIGHT)


class TestValidateBoxes:
    def test_rejects_empty_list(self) -> None:
        with pytest.raises(remover.NoRegionsError):
            validate_boxes([], SAMPLE_WIDTH, SAMPLE_HEIGHT)

    def test_multiple_boxes(self) -> None:
        boxes = [
            WatermarkBox(x=10, y=10, width=50, height=30),
            WatermarkBox(x=500, y=400, width=100, height=50),
        ]
        validate_boxes(boxes, SAMPLE_WIDTH, SAMPLE_HEIGHT)


class TestStaticMask:
    def test_mask_covers_watermark_region(self) -> None:
        mask = create_static_mask((SAMPLE_HEIGHT, SAMPLE_WIDTH, 3), [SAMPLE_WATERMARK_BOX])
        box = SAMPLE_WATERMARK_BOX
        region = mask[box.y : box.y + box.height, box.x : box.x + box.width]
        assert region.sum() == box.width * box.height * 255

    def test_multiple_regions_union(self) -> None:
        boxes = [
            WatermarkBox(x=0, y=0, width=20, height=20),
            WatermarkBox(x=100, y=100, width=30, height=30),
        ]
        mask = create_static_mask((200, 200, 3), boxes)
        assert mask[10, 10] == 255
        assert mask[110, 115] == 255


class TestProcessingMasks:
    def test_prepare_shrinks_inpaint_mask(self) -> None:
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[40:60, 40:60] = 255
        inpaint_mask, _ = prepare_processing_masks(mask, shrink_px=3, feather_px=0.0)
        assert inpaint_mask.sum() < mask.sum()
        assert np.any(inpaint_mask)

    def test_composite_preserves_outside_region(self) -> None:
        original = np.full((32, 32, 3), 100, dtype=np.uint8)
        inpainted = np.full((32, 32, 3), 200, dtype=np.uint8)
        alpha = np.zeros((32, 32), dtype=np.float32)
        alpha[10:20, 10:20] = 1.0
        out = composite_inpaint(original, inpainted, alpha)
        assert np.all(out[0, 0] == 100)
        assert np.all(out[15, 15] == 200)

    def test_sharpen_regions_noop_when_disabled(self) -> None:
        frame = np.random.randint(0, 255, (24, 24, 3), dtype=np.uint8)
        alpha = np.zeros((24, 24), dtype=np.float32)
        alpha[8:16, 8:16] = 1.0
        out = sharpen_regions(frame, alpha, strength=0.0)
        np.testing.assert_array_equal(out, frame)


class TestInpaintFrame:
    def test_empty_mask_returns_unchanged(self) -> None:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        mask = np.zeros((48, 64), dtype=np.uint8)
        out = inpaint_frame(frame, mask)
        np.testing.assert_array_equal(out, frame)

    def test_inpaint_modifies_masked_pixels(self) -> None:
        frame = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (48, 1))
        frame = np.stack([frame, frame // 2, 255 - frame], axis=2)
        mask = np.zeros((48, 64), dtype=np.uint8)
        mask[20:30, 20:40] = 255
        out = inpaint_frame(frame, mask, radius=3.0)
        assert not np.array_equal(out[20:30, 20:40], frame[20:30, 20:40])
