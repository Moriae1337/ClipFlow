"""Constant-frame-rate proxies that let window shot detection read variable-frame-rate sources."""

from __future__ import annotations

import json
import math
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Optional, Tuple


def probe_frame_rates(path) -> Tuple[Fraction, Optional[Fraction]]:
    """Return the first video stream's base (``r_frame_rate``) and average frame rates.

    :returns: An unknown average (``0/0``) is ``None``; callers treat it as variable.
    :raises ValueError: No readable video stream or base frame rate.
    """
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate,avg_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    try:
        stream = json.loads(result.stdout)["streams"][0]
        base = Fraction(stream["r_frame_rate"])
        numerator, _, denominator = stream["avg_frame_rate"].partition("/")
        average = Fraction(int(numerator), int(denominator)) if int(denominator or 1) else None
    except (KeyError, IndexError, ValueError, ZeroDivisionError) as error:
        raise ValueError("Missing video frame rate") from error
    if base <= 0:
        raise ValueError("Missing video frame rate")
    return base, average


def normalize_to_cfr(source, directory, source_id: str, fps: Fraction) -> Path:
    """Write once a video-only constant-frame-rate proxy used solely for shot detection.

    Presentation times are kept, so proxy seconds are original-source seconds.

    :param source_id: Content identity of ``source``; it names the reusable proxy.
    :raises subprocess.CalledProcessError: ffmpeg could not decode or encode the source.
    """
    if fps <= 0:
        raise ValueError("Proxy frame rate must be positive")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{source_id[:16]}-cfr-{fps.numerator}-{fps.denominator}.mp4"
    if target.is_file():
        return target
    temporary = target.with_name(target.stem + ".tmp.mp4")
    try:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(source), "-map", "0:v:0", "-an",
             # Detection reads 320x180 and motion 160x120 frames, so a 360 px proxy loses nothing.
             "-vf", "scale=-2:'min(360,ih)'", "-fps_mode", "cfr", "-r", str(fps),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-g", str(math.ceil(fps)),
             str(temporary)],
            check=True, capture_output=True, timeout=3600,
        )
        # A crash never leaves a half-written proxy under the reusable name.
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
