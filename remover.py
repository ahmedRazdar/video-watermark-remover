#!/usr/bin/env python3
"""
Core watermark removal pipeline.

Applies a fixed static mask (one or more bounding boxes) on every frame,
inpaints those regions, encodes with FFmpeg libx264 (CRF 18), and restores audio.
"""

from __future__ import annotations

import argparse
import gc
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Iterator

ProgressCallback = Callable[[float, str], None]

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
GC_INTERVAL_FRAMES = 120
DEFAULT_INPAINT_RADIUS = 3.0
DEFAULT_CRF = 18
DEFAULT_FFMPEG_PRESET = "medium"
DEFAULT_MASK_SHRINK_PX = 2
DEFAULT_MASK_FEATHER_PX = 3.0
DEFAULT_SHARPEN_STRENGTH = 0.0

__all__ = [
    "DEFAULT_CRF",
    "DEFAULT_FFMPEG_PRESET",
    "DEFAULT_INPAINT_RADIUS",
    "DEFAULT_MASK_FEATHER_PX",
    "DEFAULT_MASK_SHRINK_PX",
    "DEFAULT_SHARPEN_STRENGTH",
    "AudioProcessingError",
    "FFmpegNotFoundError",
    "InpaintMethod",
    "InvalidBoundingBoxError",
    "NoRegionsError",
    "NoTemplatesError",
    "RemovalConfig",
    "RemovalError",
    "RemovalResult",
    "SUPPORTED_EXTENSIONS",
    "UnsupportedFormatError",
    "VideoInfo",
    "VideoOpenError",
    "WatermarkBox",
    "config_from_box",
    "composite_inpaint",
    "create_static_mask",
    "draw_boxes_overlay",
    "draw_mask_overlay",
    "encode_video_ffmpeg",
    "inpaint_frame",
    "prepare_processing_masks",
    "sharpen_regions",
    "probe_video",
    "read_video_frame",
    "remove_watermark",
    "validate_box",
    "validate_boxes",
    "validate_extension",
    "validate_input_video",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RemovalError(Exception):
    """Base error for the removal pipeline."""


class UnsupportedFormatError(RemovalError):
    """Raised when the file extension or codec cannot be processed."""


class InvalidBoundingBoxError(RemovalError):
    """Raised when watermark coordinates fall outside the frame."""


class NoRegionsError(RemovalError):
    """Raised when no static watermark regions were provided."""


# Backward-compatible alias
NoTemplatesError = NoRegionsError


class VideoOpenError(RemovalError):
    """Raised when OpenCV cannot open or decode the input video."""


class FFmpegNotFoundError(RemovalError):
    """Raised when FFmpeg is required but not installed on PATH."""


class AudioProcessingError(RemovalError):
    """Raised when audio extraction or muxing fails unexpectedly."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class InpaintMethod(str, Enum):
    TELEA = "telea"
    NS = "ns"

    def to_opencv_flag(self) -> int:
        return cv2.INPAINT_TELEA if self is InpaintMethod.TELEA else cv2.INPAINT_NS


@dataclass(frozen=True)
class WatermarkBox:
    x: int
    y: int
    width: int
    height: int

    def as_slice(self) -> tuple[slice, slice]:
        return (
            slice(self.y, self.y + self.height),
            slice(self.x, self.x + self.width),
        )


@dataclass
class RemovalConfig:
    input_path: Path
    output_path: Path
    boxes: list[WatermarkBox] = field(default_factory=list)
    method: InpaintMethod = InpaintMethod.TELEA
    inpaint_radius: float = DEFAULT_INPAINT_RADIUS
    mask_shrink_px: int = DEFAULT_MASK_SHRINK_PX
    mask_feather_px: float = DEFAULT_MASK_FEATHER_PX
    sharpen_strength: float = DEFAULT_SHARPEN_STRENGTH
    crf: int = DEFAULT_CRF
    ffmpeg_preset: str = DEFAULT_FFMPEG_PRESET


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int


@dataclass(frozen=True)
class RemovalResult:
    frames_processed: int
    audio_present: bool
    audio_muxed: bool
    region_count: int = 0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_extension(path: Path, allowed: frozenset[str] | None = None) -> None:
    allowed = allowed or SUPPORTED_EXTENSIONS
    suffix = path.suffix.lower()
    if suffix not in allowed:
        supported = ", ".join(sorted(allowed))
        raise UnsupportedFormatError(
            f"Unsupported file format '{suffix or '(none)'}'. "
            f"Supported extensions: {supported}."
        )


def validate_box(box: WatermarkBox, frame_width: int, frame_height: int) -> None:
    if frame_width <= 0 or frame_height <= 0:
        raise InvalidBoundingBoxError("Video frame dimensions are not available.")
    if box.width <= 0 or box.height <= 0:
        raise InvalidBoundingBoxError(
            f"Watermark width and height must be positive (got {box.width}x{box.height})."
        )
    if box.x < 0 or box.y < 0:
        raise InvalidBoundingBoxError(
            f"Watermark position must be non-negative (got x={box.x}, y={box.y})."
        )
    if box.x + box.width > frame_width or box.y + box.height > frame_height:
        raise InvalidBoundingBoxError(
            f"Watermark box ({box.x}, {box.y}, {box.width}, {box.height}) "
            f"extends beyond the frame ({frame_width}x{frame_height})."
        )


def validate_boxes(
    boxes: list[WatermarkBox],
    frame_width: int,
    frame_height: int,
) -> None:
    if not boxes:
        raise NoRegionsError(
            "Add at least one static watermark region using the bounding box selector."
        )
    for index, box in enumerate(boxes, start=1):
        try:
            validate_box(box, frame_width, frame_height)
        except InvalidBoundingBoxError as exc:
            raise InvalidBoundingBoxError(f"Region {index}: {exc}") from exc


def validate_input_video(path: Path, allowed: frozenset[str] | None = None) -> VideoInfo:
    resolved = path.resolve()
    if not resolved.is_file():
        raise RemovalError(f"Input file not found: {resolved}")

    validate_extension(resolved, allowed)

    try:
        info = probe_video(resolved)
    except VideoOpenError:
        raise
    except RemovalError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise VideoOpenError(f"Could not read video metadata from {resolved}: {exc}") from exc

    if info.width <= 0 or info.height <= 0:
        raise VideoOpenError(
            f"Invalid video dimensions ({info.width}x{info.height}). "
            "The file may be corrupt or use an unsupported codec."
        )

    try:
        read_video_frame(resolved, 0)
    except RemovalError as exc:
        raise VideoOpenError(
            f"Video opened but no frames could be decoded. "
            f"Try re-encoding to H.264 MP4 with FFmpeg. Details: {exc}"
        ) from exc

    return info


# ---------------------------------------------------------------------------
# Static region masks (fixed coordinates for the entire video)
# ---------------------------------------------------------------------------


def create_static_mask(
    frame_shape: tuple[int, ...],
    boxes: list[WatermarkBox],
) -> np.ndarray:
    """
    Build one binary mask from fixed bounding boxes.

    The same mask is reused on every frame — watermarks must not move.
    """
    height, width = frame_shape[:2]
    validate_boxes(boxes, width, height)

    mask = np.zeros((height, width), dtype=np.uint8)
    for box in boxes:
        y_slice, x_slice = box.as_slice()
        mask[y_slice, x_slice] = 255
    return mask


# ---------------------------------------------------------------------------
# Inpainting
# ---------------------------------------------------------------------------


def inpaint_frame(
    frame: np.ndarray,
    mask: np.ndarray,
    method: InpaintMethod = InpaintMethod.TELEA,
    radius: float = 3.0,
) -> np.ndarray:
    if radius <= 0:
        raise RemovalError("Inpaint radius must be greater than zero.")
    if not np.any(mask):
        return frame
    return cv2.inpaint(frame, mask, radius, method.to_opencv_flag())


def prepare_processing_masks(
    mask: np.ndarray,
    shrink_px: int = 0,
    feather_px: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build an inpaint mask (possibly eroded) and a soft alpha map for blending.

    Shrinking limits inpainting to the watermark core; feathering blends the
    filled region into surrounding pixels to reduce hard edges and smear.
    """
    if mask.ndim != 2:
        raise RemovalError("Mask must be a single-channel uint8 image.")

    inpaint_mask = mask.copy()
    if shrink_px > 0:
        kernel_size = shrink_px * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        eroded = cv2.erode(inpaint_mask, kernel, iterations=1)
        if np.any(eroded):
            inpaint_mask = eroded

    if feather_px > 0:
        ksize = int(max(3, round(feather_px * 2) + 1))
        if ksize % 2 == 0:
            ksize += 1
        alpha = cv2.GaussianBlur(
            mask.astype(np.float32) / 255.0,
            (ksize, ksize),
            feather_px,
        )
    else:
        alpha = (mask > 0).astype(np.float32)

    return inpaint_mask, np.clip(alpha, 0.0, 1.0)


def composite_inpaint(
    original: np.ndarray,
    inpainted: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Blend inpainted pixels over the original using a per-pixel alpha map."""
    if not np.any(alpha > 0):
        return original
    weight = alpha[..., np.newaxis]
    blended = (
        inpainted.astype(np.float32) * weight
        + original.astype(np.float32) * (1.0 - weight)
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def sharpen_regions(
    frame: np.ndarray,
    alpha: np.ndarray,
    strength: float = 0.35,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply mild unsharp masking only inside the watermark blend region."""
    if strength <= 0 or not np.any(alpha > 0):
        return frame
    blurred = cv2.GaussianBlur(frame, (0, 0), sigma)
    sharpened = cv2.addWeighted(frame, 1.0 + strength, blurred, -strength, 0)
    return composite_inpaint(frame, sharpened, alpha)


# ---------------------------------------------------------------------------
# Video I/O
# ---------------------------------------------------------------------------


def _open_capture(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoOpenError(
            f"Could not open video: {path}. "
            "Check that the file is not corrupt and the codec is supported."
        )
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _video_properties(cap: cv2.VideoCapture) -> tuple[int, int, float, int]:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return width, height, fps, frame_count


def probe_video(path: Path) -> VideoInfo:
    cap = _open_capture(path)
    try:
        width, height, fps, frame_count = _video_properties(cap)
        return VideoInfo(
            width=width,
            height=height,
            fps=fps,
            frame_count=max(frame_count, 0),
        )
    finally:
        cap.release()


def read_video_frame(path: Path, frame_index: int = 0) -> np.ndarray:
    if frame_index < 0:
        raise RemovalError(f"Frame index must be >= 0 (got {frame_index}).")

    cap = _open_capture(path)
    try:
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise VideoOpenError(f"Could not read frame {frame_index} from {path}")
        return frame
    finally:
        cap.release()


def draw_boxes_overlay(
    frame: np.ndarray,
    boxes: list[WatermarkBox],
    color: tuple[int, int, int] = (46, 204, 113),
    thickness: int = 2,
) -> np.ndarray:
    """Draw all static watermark rectangles on a preview frame."""
    preview = frame.copy()
    for index, box in enumerate(boxes, start=1):
        pt1 = (box.x, box.y)
        pt2 = (box.x + box.width, box.y + box.height)
        cv2.rectangle(preview, pt1, pt2, color, thickness)
        cv2.putText(
            preview,
            str(index),
            (box.x + 4, box.y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    return preview


def draw_mask_overlay(
    frame: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (46, 204, 113),
    alpha: float = 0.45,
) -> np.ndarray:
    """Preview static inpaint regions on a frame."""
    preview = frame.copy()
    if not np.any(mask):
        return preview
    tint = np.zeros_like(preview)
    tint[:] = color
    region = mask > 0
    preview[region] = cv2.addWeighted(preview, 1 - alpha, tint, alpha, 0)[region]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, color, 2)
    return preview


def draw_box_overlay(
    frame: np.ndarray,
    box: WatermarkBox,
    color: tuple[int, int, int] = (46, 204, 113),
    thickness: int = 2,
) -> np.ndarray:
    preview = frame.copy()
    pt1 = (box.x, box.y)
    pt2 = (box.x + box.width, box.y + box.height)
    cv2.rectangle(preview, pt1, pt2, color, thickness)
    return preview


def _iter_frames(cap: cv2.VideoCapture) -> Iterator[np.ndarray]:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame


def _write_frame_png(frame: np.ndarray, path: Path) -> None:
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])


def encode_video_ffmpeg(
    frames_dir: Path,
    output_path: Path,
    fps: float,
    crf: int = DEFAULT_CRF,
    preset: str = DEFAULT_FFMPEG_PRESET,
) -> None:
    """Encode a PNG frame sequence to H.264 with visually lossless settings."""
    _require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pattern = str(frames_dir / "frame_%06d.png")
    _run_ffmpeg(
        [
            "-y",
            "-framerate",
            str(fps),
            "-i",
            pattern,
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            preset,
            "-tune",
            "film",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        "H.264 video encoding",
    )


def process_video_frames(
    config: RemovalConfig,
    mask: np.ndarray,
    frames_dir: Path,
    reported_frames: int,
    on_progress: ProgressCallback | None = None,
    progress_weight: float = 0.85,
) -> int:
    """
    Inpaint each frame with a pre-built static mask; write PNG sequence.

    No per-frame detection — coordinates are locked for the entire timeline.
    """
    radius = float(np.clip(config.inpaint_radius, 2.0, 8.0))
    shrink_px = max(0, int(config.mask_shrink_px))
    feather_px = max(0.0, float(config.mask_feather_px))
    sharpen = max(0.0, float(config.sharpen_strength))
    inpaint_mask, blend_alpha = prepare_processing_masks(
        mask,
        shrink_px=shrink_px,
        feather_px=feather_px,
    )
    logger.info(
        "Static mask: %d region(s), radius=%.1f, shrink=%d, feather=%.1f, sharpen=%.2f, method=%s",
        len(config.boxes),
        radius,
        shrink_px,
        feather_px,
        sharpen,
        config.method.value,
    )

    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = _open_capture(config.input_path)
    progress: tqdm | None = None
    frames_processed = 0

    try:
        use_tqdm = on_progress is None
        if use_tqdm:
            progress = tqdm(
                total=reported_frames if reported_frames > 0 else None,
                unit="frame",
                desc="Inpainting",
                dynamic_ncols=True,
            )

        for frame in _iter_frames(cap):
            inpainted = inpaint_frame(
                frame,
                inpaint_mask,
                method=config.method,
                radius=radius,
            )
            cleaned = composite_inpaint(frame, inpainted, blend_alpha)
            if sharpen > 0:
                cleaned = sharpen_regions(cleaned, blend_alpha, strength=sharpen)
            frames_processed += 1
            _write_frame_png(cleaned, frames_dir / f"frame_{frames_processed:06d}.png")
            del frame, cleaned

            if progress is not None:
                progress.update(1)
            elif on_progress is not None and reported_frames > 0:
                fraction = (frames_processed / reported_frames) * progress_weight
                on_progress(
                    fraction,
                    f"Inpainting frame {frames_processed:,} / {reported_frames:,}",
                )
            elif on_progress is not None:
                on_progress(0.0, f"Inpainting frame {frames_processed:,}…")

            if frames_processed % GC_INTERVAL_FRAMES == 0:
                gc.collect()

        if frames_processed == 0:
            raise VideoOpenError("No frames were read from the input video.")

        return frames_processed
    finally:
        if progress is not None:
            progress.close()
        cap.release()


# ---------------------------------------------------------------------------
# Audio handling (FFmpeg)
# ---------------------------------------------------------------------------


def _require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FFmpegNotFoundError(
            "FFmpeg not found on PATH. Install FFmpeg and re-run check_env.py."
        )
    return ffmpeg


def _run_ffmpeg(args: list[str], description: str) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *args]
    logger.debug("Running: %s", " ".join(cmd))
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    except subprocess.TimeoutExpired as exc:
        raise AudioProcessingError(f"{description} timed out.") from exc
    except OSError as exc:
        raise FFmpegNotFoundError(f"Could not run FFmpeg: {exc}") from exc

    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        raise AudioProcessingError(f"{description} failed.\n{stderr}")


def has_audio_stream(video_path: Path) -> bool:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False

    return result.returncode == 0 and "audio" in (result.stdout or "").lower()


def extract_audio(input_path: Path, audio_path: Path) -> bool:
    if not shutil.which("ffmpeg"):
        logger.info("FFmpeg not available; skipping audio extraction.")
        return False

    if not has_audio_stream(input_path):
        logger.info("Input has no audio stream; skipping extraction.")
        return False

    try:
        _run_ffmpeg(
            ["-y", "-i", str(input_path), "-vn", "-acodec", "copy", str(audio_path)],
            "Audio extraction",
        )
    except AudioProcessingError as exc:
        raise AudioProcessingError(
            "Could not extract audio from the source video. "
            "The file may use an unsupported audio codec."
        ) from exc

    if not audio_path.exists() or audio_path.stat().st_size == 0:
        logger.warning("Audio extraction produced an empty file; treating as no audio.")
        return False

    return True


def merge_audio_with_video(
    silent_video: Path,
    audio_path: Path,
    output_path: Path,
) -> None:
    _require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    _run_ffmpeg(
        [
            "-y",
            "-i",
            str(silent_video),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-shortest",
            str(output_path),
        ],
        "Audio merge",
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def config_from_box(
    input_path: Path,
    output_path: Path,
    box: WatermarkBox,
    method: InpaintMethod = InpaintMethod.TELEA,
    inpaint_radius: float = DEFAULT_INPAINT_RADIUS,
    mask_shrink_px: int = DEFAULT_MASK_SHRINK_PX,
    mask_feather_px: float = DEFAULT_MASK_FEATHER_PX,
    sharpen_strength: float = DEFAULT_SHARPEN_STRENGTH,
    crf: int = DEFAULT_CRF,
    ffmpeg_preset: str = DEFAULT_FFMPEG_PRESET,
) -> RemovalConfig:
    """Build a RemovalConfig with a single static bounding box."""
    return RemovalConfig(
        input_path=input_path,
        output_path=output_path,
        boxes=[box],
        method=method,
        inpaint_radius=inpaint_radius,
        mask_shrink_px=mask_shrink_px,
        mask_feather_px=mask_feather_px,
        sharpen_strength=sharpen_strength,
        crf=crf,
        ffmpeg_preset=ffmpeg_preset,
    )


def remove_watermark(
    config: RemovalConfig,
    on_progress: ProgressCallback | None = None,
    allowed_extensions: frozenset[str] | None = None,
) -> RemovalResult:
    input_path = config.input_path.resolve()
    output_path = config.output_path.resolve()

    info = validate_input_video(input_path, allowed_extensions)
    validate_boxes(config.boxes, info.width, info.height)
    _require_ffmpeg()

    mask = create_static_mask((info.height, info.width, 3), config.boxes)
    audio_present = has_audio_stream(input_path)
    audio_muxed = False

    with tempfile.TemporaryDirectory(prefix="wm_remove_") as tmp_dir:
        tmp = Path(tmp_dir)
        frames_dir = tmp / "frames"
        silent_video = tmp / "silent.mp4"
        audio_file = tmp / "audio.m4a"

        frame_count = process_video_frames(
            config,
            mask,
            frames_dir,
            reported_frames=info.frame_count,
            on_progress=on_progress,
            progress_weight=0.85,
        )

        del mask
        gc.collect()

        if on_progress is not None:
            on_progress(0.88, "Encoding H.264 video (libx264, CRF 18)…")

        encode_video_ffmpeg(
            frames_dir,
            silent_video,
            fps=info.fps,
            crf=config.crf,
            preset=config.ffmpeg_preset,
        )

        shutil.rmtree(frames_dir, ignore_errors=True)
        gc.collect()

        if on_progress is not None:
            on_progress(0.92, "Extracting audio…")

        if extract_audio(input_path, audio_file):
            if on_progress is not None:
                on_progress(0.96, "Merging audio with video…")
            merge_audio_with_video(silent_video, audio_file, output_path)
            audio_muxed = True
        else:
            if audio_present:
                logger.warning(
                    "Audio was detected but could not be restored; output is video-only."
                )
            shutil.copy2(silent_video, output_path)

        if on_progress is not None:
            on_progress(1.0, "Complete")

    logger.info(
        "Wrote %s (%d frames, %d static region(s))",
        output_path,
        frame_count,
        len(config.boxes),
    )
    return RemovalResult(
        frames_processed=frame_count,
        audio_present=audio_present,
        audio_muxed=audio_muxed,
        region_count=len(config.boxes),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Remove static watermarks via fixed-region inpainting.",
    )
    parser.add_argument("input", type=Path, help="Source video file")
    parser.add_argument("output", type=Path, help="Output video file")
    parser.add_argument("--x", type=int, required=True, help="Watermark left (px)")
    parser.add_argument("--y", type=int, required=True, help="Watermark top (px)")
    parser.add_argument("--width", type=int, required=True, help="Watermark width (px)")
    parser.add_argument("--height", type=int, required=True, help="Watermark height (px)")
    parser.add_argument(
        "--method",
        choices=[m.value for m in InpaintMethod],
        default=InpaintMethod.TELEA.value,
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=DEFAULT_INPAINT_RADIUS,
        help="Inpaint radius in pixels (2–4 recommended)",
    )
    parser.add_argument(
        "--shrink",
        type=int,
        default=DEFAULT_MASK_SHRINK_PX,
        help="Erode mask inward before inpainting (px)",
    )
    parser.add_argument(
        "--feather",
        type=float,
        default=DEFAULT_MASK_FEATHER_PX,
        help="Soft blend width at mask edges (px)",
    )
    parser.add_argument(
        "--sharpen",
        type=float,
        default=DEFAULT_SHARPEN_STRENGTH,
        help="Unsharp strength on watermark region only (0=off, try 0.2–0.4)",
    )
    parser.add_argument("--crf", type=int, default=DEFAULT_CRF, help="H.264 CRF (18 ≈ visually lossless)")
    parser.add_argument(
        "--preset",
        default=DEFAULT_FFMPEG_PRESET,
        choices=["medium", "slow", "slower"],
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _format_cli_error(exc: RemovalError) -> str:
    if isinstance(exc, UnsupportedFormatError):
        return f"Format error: {exc}"
    if isinstance(exc, (InvalidBoundingBoxError, NoRegionsError)):
        return str(exc)
    if isinstance(exc, FFmpegNotFoundError):
        return str(exc)
    if isinstance(exc, VideoOpenError):
        return f"Video error: {exc}"
    if isinstance(exc, AudioProcessingError):
        return f"Audio error: {exc}"
    return str(exc)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    box = WatermarkBox(x=args.x, y=args.y, width=args.width, height=args.height)
    config = config_from_box(
        input_path=args.input,
        output_path=args.output,
        box=box,
        method=InpaintMethod(args.method),
        inpaint_radius=args.radius,
        mask_shrink_px=args.shrink,
        mask_feather_px=args.feather,
        sharpen_strength=args.sharpen,
        crf=args.crf,
        ffmpeg_preset=args.preset,
    )

    try:
        result = remove_watermark(config)
        if not result.audio_muxed and result.audio_present:
            logger.warning("Output saved without audio.")
        elif not result.audio_present:
            logger.info("Source had no audio.")
    except RemovalError as exc:
        logger.error("%s", _format_cli_error(exc))
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())