"""Inspect video streams without loading the frame renderer."""

import json
import subprocess
from pathlib import Path

from clipflow.core import processes
from clipflow.core.files import cached_by_file


def probe_stream(path: Path) -> dict:
    """Return stream metadata for the first non-cover picture."""
    return dict(_first_stream(path))


@cached_by_file
def _first_stream(path: Path) -> dict:
    info = processes.run(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_streams", "-of", "json", str(path)],
        capture_output=True, timeout=60, check=True,
    )
    streams = json.loads(info.stdout)["streams"]
    if not streams:
        raise ValueError("No video stream.")
    return streams[0]


def shown_size(stream: dict) -> tuple[int, int]:
    """Return the width and height a player shows, after rotation and pixel aspect."""
    width, height = stream["width"], stream["height"]
    across, down = (int(n) for n in stream.get("sample_aspect_ratio", "1:1").split(":"))
    if across and down:
        width = round(width * across / down)
    if any(side.get("rotation", 0) % 180 for side in stream.get("side_data_list", [])):
        width, height = height, width
    return width, height


def preview_stream(source: Path, *, any_color: bool = False) -> dict:
    """Require an upright square-pixel source for rendering and analysis.

    Args:
        any_color: Accept other color tags where only shapes matter. The colors then come out slightly off.
    """
    stream = probe_stream(source)
    width, height = stream["width"], stream["height"]
    if width % 2 or height % 2 or not 0 < width * height <= 4096 * 2160:
        raise ValueError("Preview requires even dimensions up to 4096 × 2160 pixels in area.")
    if stream.get("sample_aspect_ratio", "1:1") not in ("1:1", "0:1") or has_rotation(stream):
        raise ValueError("Normalize rotation and pixel aspect before animation.")
    if not any_color and (stream.get("color_space", "unknown") not in ("bt709", "unknown", "unspecified", "gbr", "rgb") or any(
        stream.get(name, "unknown") not in ("bt709", "unknown", "unspecified")
        for name in ("color_transfer", "color_primaries")
    )):
        raise ValueError("Convert source to SDR BT.709 before rendering this preview.")
    return stream


def frame_count(path: Path) -> int:
    """Fall back to packet counting for single-frame packet formats such as FFV1."""
    count = probe_stream(path).get("nb_frames")
    if count and count != "N/A":
        return int(count)
    return int(processes.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)], timeout=300
    ).strip())


def has_rotation(stream: dict) -> bool:
    """Check for a rotation other than a whole turn."""
    return any(side.get("rotation", 0) % 360 for side in stream.get("side_data_list", []))


def is_sdr_yuv420p(stream: dict) -> bool:
    """Check the pixel format and exclude PQ and HLG transfer functions."""
    return stream.get("pix_fmt") == "yuv420p" and stream.get("color_transfer") not in {"smpte2084", "arib-std-b67"}


def probe_layout(path: str, fields: str) -> subprocess.CompletedProcess:
    """Probe the first video track, leaving failure reporting to the preview renderer."""
    entries = f"stream={fields}:stream_side_data=rotation"
    return processes.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "json", path],
        capture_output=True, text=True, timeout=60,
    )
