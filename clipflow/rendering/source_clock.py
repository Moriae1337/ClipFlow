"""Translate video-relative plan times into absolute media timestamps."""

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction

from clipflow.tracing import annotate_trace, traced


@dataclass(frozen=True)
class SourceVideoClock:
    """Origin of the selected video stream in media-clock seconds."""

    start_timestamp: Fraction

    @classmethod
    @traced("render.probe_video_clock")
    def from_source(cls, path: str) -> "SourceVideoClock":
        """Probe the first video stream origin timestamp.

        :raises RuntimeError: If the probe exits unsuccessfully.
        :raises ValueError: If the stream has no usable origin timestamp.
        """
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=start_pts,start_time,time_base",
                "-of",
                "json",
                path,
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Could not inspect video timestamps for {path}: {result.stderr.strip()}")
        try:
            stream = json.loads(result.stdout)["streams"][0]
            if stream.get("start_pts") is not None and stream.get("time_base"):
                timestamp = int(stream["start_pts"]) * Fraction(stream["time_base"])
            else:
                timestamp = Fraction(stream["start_time"])
        except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as error:
            raise ValueError(f"No usable video start timestamp for {path}") from error
        annotate_trace(video_start_timestamp=float(timestamp))
        return cls(timestamp)

    def seek_timestamp(self, source_start: float) -> str:
        """Convert a video-relative seek to media-clock seconds.

        :param source_start: Seconds from the first video frame.
        :returns: Absolute media timestamp formatted to nine decimal places.
        """
        timestamp = self.start_timestamp + Fraction(str(source_start))
        return f"{float(timestamp):.9f}"
