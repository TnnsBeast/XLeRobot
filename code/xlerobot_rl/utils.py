"""Shared folder paths and video writing."""

import shutil
import subprocess

import numpy as np

from xlerobot_rl.model import WORKSPACE

RUNS_DIR = WORKSPACE / "checkpoints"
DATASETS_DIR = WORKSPACE / "datasets"


def write_mp4(path, frames, fps):
    """Write RGB frames to an H.264 MP4 that QuickTime can play.

    This pipes the frames to the ffmpeg command (from Homebrew) instead of
    using PyAV. Stable-Baselines3 loads OpenCV, and loading PyAV in the same
    process makes macOS warn about two copies of the same ffmpeg library.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found. Install it with: brew install ffmpeg")
    height, width = frames[0].shape[:2]
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ]
    subprocess.run(cmd, input=np.stack(frames).tobytes(), check=True)
