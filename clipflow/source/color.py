"""Measure selected video frames in their native YUV codes and tagged SDR RGB."""

import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from clipflow.core import processes
from clipflow.source.inventory import probe_color_metadata


def measure_chroma(u: np.ndarray, v: np.ndarray, *, bit_depth: int) -> dict:
    """Summarize chroma distance from neutral in native and 8-bit code units.

    Returns:
        Depth scaling preserves the input range and color matrix.
    """
    if not isinstance(bit_depth, int) or bit_depth not in (8, 10):
        raise ValueError("Expected 8 or 10 bits")
    if u.ndim != 2 or not u.size or u.shape != v.shape:
        raise ValueError("Expected matching nonempty U and V planes")
    for plane in (u, v):
        if (plane.dtype.kind != "u" or plane.itemsize * 8 < bit_depth
                or plane.max() >= 2 ** bit_depth):
            raise ValueError("Expected unpacked unsigned codes within the declared depth")

    scale = 1 << (bit_depth - 8)
    neutral = 128 * scale
    magnitude = np.hypot(u.astype(float) - neutral, v.astype(float) - neutral)
    p50, p90 = np.percentile(magnitude, [50, 90]).tolist()
    codes = {"mean": float(magnitude.mean()), "p50": p50, "p90": p90}
    return {"bit_depth": bit_depth, "codes": codes,
            "codes_8bit": {key: value / scale for key, value in codes.items()}}


def measure_luma(y: np.ndarray, *, bit_depth: int, color_range: Optional[str]) -> dict:
    """Measure a single unpacked Y plane in native codes and percent of nominal span.

    Args:
        color_range: FFprobe tv or pc tag. Other tags leave percentages unknown.

    Returns:
        Unclamped levels. Excursions beyond nominal bounds do not prove clipping.
    """
    if not isinstance(bit_depth, int) or bit_depth not in (8, 10):
        raise ValueError("Expected 8 or 10 bits")
    if (y.ndim != 2 or not y.size or y.dtype.kind != "u"
            or y.itemsize * 8 < bit_depth or y.max() >= 2 ** bit_depth):
        raise ValueError("Expected an unpacked unsigned Y plane within the declared depth")

    p01, p50, p99 = np.percentile(y, [1, 50, 99]).tolist()
    codes = {"min": int(y.min()), "p01": p01, "p50": p50, "p99": p99,
             "max": int(y.max()), "mean": float(y.mean())}
    scale = 1 << (bit_depth - 8)
    bounds = {"tv": (16 * scale, 235 * scale), "pc": (0, 2 ** bit_depth - 1)}
    result: dict[str, Any] = {"bit_depth": bit_depth, "color_range": color_range, "codes": codes,
              "nominal_pct": None, "below_pct": None, "above_pct": None}
    if color_range in bounds:
        low, high = bounds[color_range]
        result["nominal_pct"] = {k: (v - low) * 100 / (high - low) for k, v in codes.items()}
        result["below_pct"] = float((y < low).mean() * 100)
        result["above_pct"] = float((y > high).mean() * 100)
    return result


def measure_rgb(rgb: np.ndarray, *, bit_depth: int) -> dict:
    """Measure native means and endpoint percentages for each full-range RGB channel.

    Args:
        rgb: Nonempty height × width × 3 array of unpacked unsigned R, G, B codes.

    Returns:
        Per-channel statistics where black_pct and white_pct count exact endpoints.
    """
    if not isinstance(bit_depth, int) or bit_depth not in (8, 10):
        raise ValueError("Expected 8 or 10 bits")
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError("Expected a nonempty RGB frame with three channels")
    maximum = (1 << bit_depth) - 1
    if rgb.dtype.kind != "u" or rgb.itemsize * 8 < bit_depth or rgb.max() > maximum:
        raise ValueError("Expected unpacked unsigned codes within the declared depth")
    return {
        name: {
            "mean": float(channel.mean()),
            "black_pct": float((channel == 0).mean() * 100),
            "white_pct": float((channel == maximum).mean() * 100),
        }
        for name, channel in zip("RGB", np.moveaxis(rgb, -1, 0))
    }


def measure_palette(rgb: np.ndarray, *, bit_depth: int, colors: int = 5) -> list[dict]:
    """Group similar RGB pixels and return up to eight swatches in descending area.

    Args:
        rgb: Nonempty height × width × 3 array of unpacked, full-range RGB codes.

    Returns:
        Eight-bit hex representatives and pixel shares in percent.
    """
    if not isinstance(bit_depth, int) or bit_depth not in (8, 10):
        raise ValueError("Expected 8 or 10 bits")
    if isinstance(colors, bool) or not isinstance(colors, int) or not 1 <= colors <= 8:
        raise ValueError("Expected 1 to 8 colors")
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError("Expected a nonempty RGB frame with three channels")
    if rgb.dtype.kind != "u" or rgb.itemsize * 8 < bit_depth or rgb.max() >= 2 ** bit_depth:
        raise ValueError("Expected unpacked unsigned codes within the declared depth")
    if bit_depth == 10:
        rgb = (rgb.astype(np.uint32) * 255 + 511) // 1023
    groups = Image.fromarray(rgb.astype(np.uint8, copy=False)).quantize(
        colors=colors, method=Image.Quantize.MAXCOVERAGE, kmeans=1, dither=Image.Dither.NONE,
    )
    counts: Any = groups.convert("RGB").getcolors(maxcolors=colors) or []  # Never more than `colors` after quantizing.
    size = rgb.shape[0] * rgb.shape[1]
    return [
        {"hex": "#" + bytes(color).hex().upper(), "share_pct": 100 * count / size}
        for count, color in sorted(counts, key=lambda item: (-item[0], item[1]))
    ]


def _clock(video: Path, index: int) -> tuple[int, Fraction]:
    """Read the origin and tick duration of the selected non-cover stream."""
    probe = processes.run([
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
    raw = processes.run([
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
    result: dict[str, Any] = {
        "luma": measure_luma(y, bit_depth=depth, color_range=meta["color_range"]),
        "chroma": measure_chroma(u, v, bit_depth=depth),
        "rgb": None, "palette": None,
    }
    if rgb_ok:
        fmt = "gbrp" if depth == 8 else "gbrp10le"
        graph = f"scale=in_color_matrix=bt709:in_range={meta['color_range']}:out_range=pc,format={fmt}"
        converted = processes.run([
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

    Args:
        timestamps: Video-relative seconds rounded to the nearest stream tick.

    Raises:
        ValueError: If a request, stream format or presentation time is unsupported.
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
