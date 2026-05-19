# Video Watermark Remover

Local tool to remove **static** watermarks from videos using OpenCV inpainting and FFmpeg H.264 encoding. Includes a Streamlit web UI and a CLI.

## Features

- **Static region masking** — select watermark area(s) once on frame 0; same coordinates applied to every frame
- **Multiple regions** — cover several fixed logos/text overlays (e.g. top-left + bottom-right)
- **High-quality export** — FFmpeg `libx264` with CRF 18 (visually lossless)
- **Audio preserved** — original audio track extracted and muxed back
- **Interactive UI** — drag bounding boxes with `streamlit-cropper`

## Requirements

- Python 3.9+
- [FFmpeg](https://ffmpeg.org/download.html) on PATH (required for encoding and audio)

## Setup

```powershell
cd video-watermark-remover
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
python check_env.py
```

## Run the Web UI

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501

1. Upload a video (MP4, AVI, MOV)
2. Draw a box around each static watermark → **Add region**
3. Click **Remove Watermark** → download the result

## CLI usage

```powershell
.\venv\Scripts\python.exe remover.py input.mp4 output.mp4 --x 420 --y 280 --width 180 --height 48
```

Optional flags: `--radius 4`, `--method telea`, `--crf 18`, `--preset medium`

## Tests

```powershell
.\venv\Scripts\python.exe scripts\create_test_video.py
.\venv\Scripts\python.exe scripts\run_tests.py
```

## Project layout

| File | Description |
|------|-------------|
| `remover.py` | Core processing pipeline |
| `app.py` | Streamlit UI |
| `check_env.py` | Environment diagnostic |
| `scripts/` | Test video generator and smoke tests |

## License

MIT
