"""Probe alpha movie streams and frame timing."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from clipflow.core import processes


@dataclass(frozen=True)
class LayerMedia:
    """Describe one video stream with presentation times and end in stream ticks."""

    path: Path
    size: tuple[int, int]
    codec: str
    pixel_format: str
    has_audio: bool
    tick: Fraction
    pts: tuple[int, ...]
    end: int

    def __post_init__(self) -> None:
        if min(self.size) <= 0 or self.tick <= 0 or not self.pts:
            raise ValueError(f"{self.path}: invalid dimensions, time base or empty video")
        if self.end <= self.pts[-1] or any(a >= b for a, b in zip(self.pts, self.pts[1:])):
            raise ValueError(f"{self.path}: expected increasing frame times and a later end")


def _probe(path: Path, *args: str) -> dict:
    """Reject partial evidence when FFprobe reports a decode error."""
    try:
        result = processes.run(
            ["ffprobe", "-v", "error", *args, "-of", "json", str(path.resolve())],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"{path}: FFprobe failed: {error}") from error
    if result.returncode or result.stderr.strip():
        raise RuntimeError(f"{path}: FFprobe failed: {result.stderr.strip()[-500:]}")
    return json.loads(result.stdout)


def probe_layer_media(path: Path) -> LayerMedia:
    """Read a resolved base or layer file without assuming constant FPS.

    Raises:
        ValueError: If the video stream or its presentation clock is ambiguous.
    """
    raw = _probe(path, "-show_entries", "stream=index,codec_type,codec_name,pix_fmt,width,height,"
                 "time_base,start_pts,duration_ts:stream_disposition=attached_pic")
    streams = raw.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"
              and not s.get("disposition", {}).get("attached_pic")]
    if len(videos) != 1:
        raise ValueError(f"{path}: expected one video stream, found {len(videos)}")
    video = videos[0]
    try:
        tick = Fraction(video["time_base"])
        end = int(video["start_pts"]) + int(video["duration_ts"])
        frames = _probe(path, "-select_streams", str(video["index"]),
                        "-show_entries", "frame=best_effort_timestamp")
        pts = tuple(int(f["best_effort_timestamp"]) for f in frames["frames"])
        size = (int(video["width"]), int(video["height"]))
        codec, pixels = video["codec_name"], video["pix_fmt"]
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"{path}: missing or invalid stream metadata or frame times") from error
    return LayerMedia(path, size, codec, pixels, any(s.get("codec_type") == "audio" for s in streams),
                      tick, pts, end)
