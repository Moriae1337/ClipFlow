"""Measure selected video frames in their native YUV codes and tagged SDR RGB."""
import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from clipflow.application.sources.chroma import measure_chroma
from clipflow.application.sources.inventory import probe_color_metadata
from clipflow.application.sources.luma import measure_luma
from clipflow.application.sources.palette import measure_palette
from clipflow.application.sources.rgb import measure_rgb


def _clock(video: Path, index: int) -> tuple[int, Fraction]:
    """Read the origin and tick duration of the selected non-cover stream."""
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", str(index),
        "-show_entries", "stream=start_pts,time_base", "-of", "json", str(video),
    ], capture_output=True, check=True, timeout=30)
    try:
        stream = json.loads(probe.stdout)["streams"][0]
        origin, tick = int(stream["start_pts"]), Fraction(stream["time_base"])
        if tick <= 0:
            raise ValueError
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError) as error:
        raise ValueError("Missing video presentation clock") from error
    return origin, tick


def _decode(video: Path, meta: dict, target: int, tick: Fraction) -> tuple[bytes, int, int, int]:
    """Keep original presentation timestamps and sample at or after the target tick."""
    # Seek slightly early so decimal seek rounding cannot skip the target frame.
    seek = ["-seek_timestamp", "1", "-ss", f"{float(target * tick) - 1:.6f}"] if target * tick > 1 else []
    raw = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostdin", "-copyts", *seek, "-noautorotate", "-i", str(video),
        "-map", f"0:{meta['stream_index']}", "-vf", f"trim=start_pts={target},trim=end_frame=1,showinfo=checksum=0",
        "-frames:v", "1", "-fps_mode", "passthrough", "-f", "rawvideo", "-",
    ], capture_output=True, check=True, timeout=45)
    log = raw.stderr.decode(errors="replace")
    clock = re.search(r"Parsed_showinfo[^\n]*config in time_base:\s*(\d+/\d+)", log)
    frame = re.search(r"Parsed_showinfo[^\n]* n:\s*0\s+pts:\s*(-?\d+)[^\n]* fmt:(\w+)[^\n]* s:(\d+)x(\d+)", log)
    if not raw.stdout:
        raise ValueError("No frame at or after requested video time")
    if not clock or Fraction(clock[1]) != tick or not frame or frame[2] != meta["pixel_format"]:
        raise ValueError("Cannot verify decoded frame format or presentation time")
    return raw.stdout, int(frame[1]), int(frame[3]), int(frame[4])


def _measure(raw: bytes, w: int, h: int, depth: int, meta: dict, colors: int, rgb_ok: bool) -> dict:
    """Measure full-resolution planes, converting the same sample to RGB when tagged."""
    dtype = "u1" if depth == 8 else "<u2"
    size = w * h
    cw, ch = (w + 1) // 2, (h + 1) // 2
    samples = np.frombuffer(raw, dtype=dtype)
    y = samples[:size].reshape(h, w)
    u, v = samples[size:].reshape(2, ch, cw)
    result = {
        "luma": measure_luma(y, bit_depth=depth, color_range=meta["color_range"]),
        "chroma": measure_chroma(u, v, bit_depth=depth),
        "rgb": None, "palette": None,
    }
    if rgb_ok:
        fmt = "gbrp" if depth == 8 else "gbrp10le"
        graph = f"scale=in_color_matrix=bt709:in_range={meta['color_range']}:out_range=pc,format={fmt}"
        converted = subprocess.run([
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", meta["pixel_format"],
            "-i", "-", "-vf", graph, "-frames:v", "1", "-f", "rawvideo", "-",
        ], input=raw, capture_output=True, check=True, timeout=30)
        g, b, r = np.frombuffer(converted.stdout, dtype=dtype).reshape(3, h, w)
        rgb = np.stack([r, g, b], axis=-1)
        result["rgb"] = measure_rgb(rgb, bit_depth=depth)
        result["palette"] = measure_palette(rgb, bit_depth=depth, colors=colors)
    return result


def analyze_color(video: Path, timestamps: list[float], colors: int = 5) -> dict:
    """Measure frames in request order, sampling from the video stream origin.

    :param timestamps: Video-relative seconds rounded to the nearest stream tick.
    :raises ValueError: If a request, stream format or presentation time is unsupported.
    """
    if not 1 <= len(timestamps) <= 16 or any(not math.isfinite(t) or t < 0 for t in timestamps):
        raise ValueError("Expected 1 to 16 finite nonnegative timestamps")
    if isinstance(colors, bool) or not isinstance(colors, int) or not 1 <= colors <= 8:
        raise ValueError("Expected 1 to 8 colors")
    meta = probe_color_metadata(video)
    depth = {"yuv420p": 8, "yuv420p10le": 10}.get(meta["pixel_format"])
    if depth is None or meta["bit_depth"] not in (None, depth):
        raise ValueError("Expected consistent yuv420p or yuv420p10le video")
    rgb_ok = meta["color_range"] in ("tv", "pc") and all(
        meta[key] == "bt709" for key in ("color_space", "color_transfer", "color_primaries")
    )
    warnings = [] if rgb_ok else ["RGB and palette require tagged BT.709 SDR and a known range."]
    origin, tick = _clock(video, meta["stream_index"])
    cache = {}
    frames = []
    for t in timestamps:
        target = origin + round(Fraction(str(t)) / tick)
        if target not in cache:
            raw, pts, w, h = _decode(video, meta, target, tick)
            stats = _measure(raw, w, h, depth, meta, colors, rgb_ok)
            cache[target] = {"sampled_seconds": float((pts - origin) * tick), **stats}
        frames.append({"requested_seconds": t, **cache[target]})
    return {"metadata": meta, "warnings": warnings, "frames": frames}
