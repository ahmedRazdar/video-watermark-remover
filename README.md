# Video Watermark Remover

[![CI](https://github.com/ahmedRazdar/video-watermark-remover/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmedRazdar/video-watermark-remover/actions/workflows/ci.yml)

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

Optional flags: `--radius 3`, `--shrink 2`, `--feather 3`, `--sharpen 0.3`, `--method telea`, `--crf 18`, `--preset medium`

## Quality tips

Inpainting **fills** the watermark area from nearby pixels — it cannot invent detail that was never in the video. The rest of the frame is left unchanged; only the boxed region is blended.

| Setting | Effect |
|---------|--------|
| **Tight bounding box** | Draw only over the logo/text, not extra background |
| **Inpaint radius (2–4)** | Lower = less smear inside the logo |
| **Mask shrink** | Inpaint the center; original pixels at the box edge blend back in |
| **Edge feather** | Soft transition so the patch does not look like a hard rectangle |
| **Regional sharpen** | Mild unsharp inside the watermark area only (try 0.2–0.4) |
| **CRF 16–18, preset slow** | Keeps H.264 re-encode visually close to the source |

For moving watermarks or film-grade restoration, you would need ML-based tools (e.g. LaMa, ProPainter) — out of scope for this lightweight local tool.

## Tests

Install dev dependencies:

```powershell
pip install -r requirements-dev.txt
```

Run all tests:

```powershell
pytest tests/ -v
```

Unit tests only (no FFmpeg pipeline):

```powershell
pytest tests/ -v -m "not integration"
```

Legacy wrapper:

```powershell
python scripts/run_tests.py
```

## Docker

Build and run the Streamlit UI:

```powershell
docker compose up --build
```

Open http://localhost:8501

Or with plain Docker:

```powershell
docker build -t video-watermark-remover .
docker run -p 8501:8501 video-watermark-remover
```

## CI/CD

GitHub Actions (`.github/workflows/ci.yml`) on every push/PR to `main`:

- **Ruff** lint on source and tests
- **pytest** unit + integration tests (Ubuntu + FFmpeg)
- **Coverage** report
- **Docker** image build verification

## Project layout

| File | Description |
|------|-------------|
| `remover.py` | Core processing pipeline |
| `app.py` | Streamlit UI |
| `check_env.py` | Environment diagnostic |
| `tests/` | Pytest unit and integration tests |
| `Dockerfile` | Container image for the web UI |
| `docker-compose.yml` | One-command local deployment |
| `.github/workflows/ci.yml` | CI pipeline |
| `scripts/` | Helpers and test video generator |
## License

MIT
