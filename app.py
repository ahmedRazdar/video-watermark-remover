#!/usr/bin/env python3
"""Streamlit UI for the local video watermark remover."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import cv2
import streamlit as st
from PIL import Image
from streamlit_cropper import st_cropper

import remover
from remover import (
    FFmpegNotFoundError,
    InpaintMethod,
    InvalidBoundingBoxError,
    NoRegionsError,
    RemovalConfig,
    RemovalError,
    UnsupportedFormatError,
    VideoInfo,
    VideoOpenError,
    WatermarkBox,
    create_static_mask,
    draw_boxes_overlay,
    draw_mask_overlay,
    read_video_frame,
    remove_watermark,
    validate_input_video,
)

DEFAULT_INPAINT_RADIUS = getattr(remover, "DEFAULT_INPAINT_RADIUS", 4.0)

ALLOWED_EXTENSIONS = frozenset({".mp4", ".avi", ".mov"})
APP_DIR = Path(tempfile.gettempdir()) / "video_watermark_remover"
APP_DIR.mkdir(parents=True, exist_ok=True)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; max-width: 1200px; }
        div[data-testid="stMetricValue"] { font-size: 1.25rem; }
        .hint { color: #6b7280; font-size: 0.92rem; margin-bottom: 0.75rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _bgr_to_pil(frame) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _bgr_to_rgb(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _save_upload(uploaded_file, upload_key: str) -> Path:
    suffix = Path(uploaded_file.name).suffix.lower()
    safe_key = "".join(c if c.isalnum() or c in "._-" else "_" for c in upload_key)
    dest = APP_DIR / f"upload_{safe_key}{suffix}"
    dest.write_bytes(uploaded_file.getbuffer())
    return dest


def _default_box(info: VideoInfo) -> WatermarkBox:
    w = max(40, info.width // 6)
    h = max(20, info.height // 12)
    return WatermarkBox(
        x=max(0, info.width - w - 16),
        y=max(0, info.height - h - 16),
        width=w,
        height=h,
    )


def _box_to_default_coords(box: WatermarkBox) -> tuple[int, int, int, int]:
    return (box.x, box.x + box.width, box.y, box.y + box.height)


def _crop_rect_to_box(rect: dict[str, Any], info: VideoInfo) -> WatermarkBox:
    left = max(0, min(int(rect.get("left", 0)), info.width - 1))
    top = max(0, min(int(rect.get("top", 0)), info.height - 1))
    width = max(1, min(int(rect.get("width", 0)), info.width - left))
    height = max(1, min(int(rect.get("height", 0)), info.height - top))
    return WatermarkBox(x=left, y=top, width=width, height=height)


def _init_session() -> None:
    defaults = {
        "video_path": None,
        "video_info": None,
        "upload_key": None,
        "processed_path": None,
        "processed_frames": None,
        "watermark_boxes": [],
        "boxes_upload_key": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _reset_outputs() -> None:
    st.session_state.processed_path = None
    st.session_state.processed_frames = None


def _clear_boxes() -> None:
    st.session_state.watermark_boxes = []


def _boxes_for_upload(upload_key: str) -> list[WatermarkBox]:
    if st.session_state.boxes_upload_key != upload_key:
        st.session_state.watermark_boxes = []
        st.session_state.boxes_upload_key = upload_key
    return st.session_state.watermark_boxes


def _render_settings() -> tuple[InpaintMethod, float, str, int]:
    st.sidebar.header("Inpainting")
    method_label = st.sidebar.selectbox(
        "Algorithm",
        options=["Telea (recommended)", "Navier-Stokes"],
        index=0,
    )
    method = InpaintMethod.NS if "Navier" in method_label else InpaintMethod.TELEA
    radius = st.sidebar.slider(
        "Inpaint radius (px)",
        min_value=2.0,
        max_value=8.0,
        value=DEFAULT_INPAINT_RADIUS,
        step=0.5,
        help="Keep small (3–5) so only the logo area is blended.",
    )

    st.sidebar.header("Output quality")
    preset = st.sidebar.selectbox(
        "H.264 preset",
        options=["medium", "slow", "slower"],
        index=0,
    )
    crf = st.sidebar.slider(
        "CRF (quality)",
        min_value=15,
        max_value=23,
        value=18,
        help="18 is visually lossless for the rest of the frame.",
    )
    return method, radius, preset, crf


def _interactive_crop_rect(
    frame,
    info: VideoInfo,
    upload_key: str,
) -> WatermarkBox:
    pil_image = _bgr_to_pil(frame)
    default = _default_box(info)

    rect = st_cropper(
        pil_image,
        realtime_update=True,
        box_color="#3498db",
        return_type="box",
        should_resize_image=True,
        default_coords=_box_to_default_coords(default),
        key=f"wm_cropper_{upload_key}",
    )

    if not rect or rect.get("width", 0) < 1 or rect.get("height", 0) < 1:
        return default
    return _crop_rect_to_box(rect, info)


def _render_box_list(boxes: list[WatermarkBox]) -> None:
    if not boxes:
        st.info(
            "No regions yet — draw a box around each **static** watermark on the "
            "frame below, then click **Add region**."
        )
        return

    st.caption(f"{len(boxes)} locked region(s) — same coordinates on every frame")
    for idx, box in enumerate(boxes):
        c1, c2 = st.columns([4, 1])
        with c1:
            st.text(
                f"#{idx + 1}: x={box.x}, y={box.y}, "
                f"width={box.width}, height={box.height}"
            )
        with c2:
            if st.button("Remove", key=f"rm_box_{idx}"):
                boxes.pop(idx)
                st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Video Watermark Remover",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _init_session()

    st.title("Video Watermark Remover")
    st.markdown(
        "Upload a video, mark each **static** watermark once on the first frame, "
        "then process. Regions stay locked at the same pixel coordinates for the "
        "entire video — fast and blur-free."
    )

    uploaded = st.file_uploader("Choose a video", type=["mp4", "avi", "mov"])

    if uploaded is None:
        st.info("Upload a video file to begin.")
        return

    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        st.error(f"Unsupported format `{suffix}`. Use MP4, AVI, or MOV.")
        return

    upload_key = f"{uploaded.name}_{uploaded.size}"
    if st.session_state.upload_key != upload_key:
        st.session_state.upload_key = upload_key
        st.session_state.video_path = _save_upload(uploaded, upload_key)
        try:
            st.session_state.video_info = validate_input_video(
                st.session_state.video_path,
                allowed=ALLOWED_EXTENSIONS,
            )
        except RemovalError as exc:
            st.error(str(exc))
            return
        _reset_outputs()
        _clear_boxes()
        st.session_state.boxes_upload_key = None

    video_path: Path = st.session_state.video_path
    info: VideoInfo = st.session_state.video_info
    boxes = _boxes_for_upload(upload_key)

    method, radius, preset, crf = _render_settings()

    col_meta1, col_meta2, col_meta3, col_meta4 = st.columns(4)
    col_meta1.metric("Resolution", f"{info.width} × {info.height}")
    col_meta2.metric("FPS", f"{info.fps:.2f}")
    col_meta3.metric("Frames", f"{info.frame_count:,}" if info.frame_count else "—")
    duration = info.frame_count / info.fps if info.frame_count and info.fps else 0
    col_meta4.metric("Duration", f"{duration:.1f}s" if duration else "—")

    st.subheader("Source preview")
    st.video(str(video_path))

    st.subheader("Static watermark regions")
    st.markdown(
        '<p class="hint">Use the <strong>first frame</strong> to place boxes. '
        "Each region is saved at fixed pixel coordinates and applied to "
        "<strong>every frame</strong> — no motion tracking or template scanning.</p>",
        unsafe_allow_html=True,
    )

    try:
        frame = read_video_frame(video_path, 0)
    except RemovalError as exc:
        st.error(str(exc))
        return

    box = _interactive_crop_rect(frame, info, upload_key)

    col_add, col_clear = st.columns([1, 1])
    with col_add:
        if st.button("➕ Add region", type="primary", use_container_width=True):
            boxes.append(box)
            st.success(
                f"Added region #{len(boxes)} at "
                f"x={box.x}, y={box.y}, {box.width}×{box.height} px."
            )
            st.rerun()
    with col_clear:
        if st.button("Clear all regions", use_container_width=True):
            _clear_boxes()
            st.rerun()

    _render_box_list(boxes)

    if boxes:
        st.subheader("Mask preview (frame 0)")
        mask = create_static_mask(frame.shape, boxes)
        preview = draw_mask_overlay(frame, mask)
        c1, c2 = st.columns(2)
        with c1:
            st.image(_bgr_to_rgb(draw_boxes_overlay(frame, boxes)), caption="Bounding boxes")
        with c2:
            st.image(
                _bgr_to_rgb(preview),
                caption="Green = pixels inpainted on every frame",
            )

    st.divider()
    st.subheader("Process")

    if st.button(
        "Remove Watermark",
        type="primary",
        use_container_width=True,
        disabled=not boxes,
    ):
        _reset_outputs()
        output_path = APP_DIR / f"output_{upload_key}.mp4"
        config = RemovalConfig(
            input_path=video_path,
            output_path=output_path,
            boxes=list(boxes),
            method=method,
            inpaint_radius=radius,
            crf=crf,
            ffmpeg_preset=preset,
        )

        progress_bar = st.progress(0, text="Starting…")
        status_line = st.empty()

        def on_progress(fraction: float, message: str) -> None:
            progress_bar.progress(min(max(fraction, 0.0), 1.0), text=message)
            status_line.caption(message)

        try:
            with st.spinner("Processing video…"):
                result = remove_watermark(
                    config,
                    on_progress=on_progress,
                    allowed_extensions=ALLOWED_EXTENSIONS,
                )
            st.session_state.processed_path = output_path
            st.session_state.processed_frames = result.frames_processed
            progress_bar.progress(1.0, text="Done")
            msg = (
                f"Finished — {result.frames_processed:,} frames, "
                f"{result.region_count} static region(s)."
            )
            if not result.audio_present:
                st.success(msg)
                st.info("Source had no audio track; output is video only.")
            elif result.audio_muxed:
                st.success(f"{msg} Audio restored.")
            else:
                st.success(msg)
                st.warning("Audio could not be muxed; output may be video-only.")
        except FFmpegNotFoundError as exc:
            st.error(str(exc))
            st.info("Install FFmpeg: `winget install Gyan.FFmpeg` then restart.")
        except (NoRegionsError, InvalidBoundingBoxError) as exc:
            st.error(str(exc))
        except (UnsupportedFormatError, VideoOpenError, RemovalError) as exc:
            st.error(str(exc))

    if st.session_state.processed_path and Path(st.session_state.processed_path).is_file():
        st.subheader("Download")
        out_path = Path(st.session_state.processed_path)
        st.video(str(out_path))
        st.download_button(
            label="Download Processed Video",
            data=out_path.read_bytes(),
            file_name=f"clean_{Path(uploaded.name).stem}.mp4",
            mime="video/mp4",
            type="primary",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
