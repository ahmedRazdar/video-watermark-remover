#!/usr/bin/env python3
"""Verify Python, OpenCV, NumPy, and system FFmpeg are available."""

from __future__ import annotations

import shutil
import subprocess
import sys


def check_python() -> bool:
    version = sys.version_info
    print(f"Python: {sys.executable}")
    print(f"  version: {sys.version.split()[0]} ({version.major}.{version.minor}.{version.micro})")
    if version < (3, 9):
        print("  [WARN] Python 3.9+ is recommended for this project.")
        return False
    print("  [OK]")
    return True


def check_numpy() -> bool:
    try:
        import numpy as np

        print(f"NumPy: {np.__version__}")
        print("  [OK]")
        return True
    except ImportError as exc:
        print(f"NumPy: [FAIL] {exc}")
        return False


def check_opencv() -> bool:
    try:
        import cv2

        print(f"OpenCV: {cv2.__version__}")
        build = cv2.getBuildInformation()
        if "FFMPEG" in build and "YES" in build.split("FFMPEG")[1][:20]:
            print("  FFmpeg support in OpenCV build: yes")
        else:
            print("  FFmpeg support in OpenCV build: unknown (system FFmpeg still used for muxing)")
        print("  [OK]")
        return True
    except ImportError as exc:
        print(f"OpenCV: [FAIL] {exc}")
        return False


def check_ffmpeg() -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("FFmpeg: [FAIL] not found on PATH")
        print("  Install from https://ffmpeg.org/download.html and add to PATH.")
        return False

    print(f"FFmpeg: {ffmpeg}")
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        first_line = (result.stdout or result.stderr).splitlines()[0]
        print(f"  {first_line}")
        if result.returncode != 0:
            print("  [FAIL] ffmpeg -version returned non-zero exit code")
            return False
        print("  [OK]")
        return True
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"  [FAIL] could not run ffmpeg: {exc}")
        return False


def main() -> int:
    print("=" * 50)
    print("Environment diagnostic")
    print("=" * 50)

    results = [
        check_python(),
        check_numpy(),
        check_opencv(),
        check_ffmpeg(),
    ]

    print("=" * 50)
    if all(results):
        print("All checks passed.")
        return 0
    print("Some checks failed. Fix the issues above and re-run.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
