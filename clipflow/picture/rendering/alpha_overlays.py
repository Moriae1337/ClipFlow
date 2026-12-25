"""Check full-length alpha layers and composite them on an SDR video."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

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


def _timing_problem(base: LayerMedia, layer: LayerMedia) -> str:
    """Compare presentation clocks without rounding to a nominal frame rate."""
    if len(base.pts) != len(layer.pts):
        return f"frame count: expected {len(base.pts)}, got {len(layer.pts)}"
    # Quantization can contribute half a tick per clock. Equal clocks need no conversion.
    tolerance = (base.tick + layer.tick) / 2 if base.tick != layer.tick else Fraction(0)
    for i, (a, b) in enumerate(zip(base.pts, layer.pts)):
        expected, actual = a * base.tick, b * layer.tick
        if abs(actual - expected) > tolerance:
            return f"frame {i}: expected {float(expected):.9f} s, got {float(actual):.9f} s"
    expected, actual = base.end * base.tick, layer.end * layer.tick
    if abs(actual - expected) > tolerance:
        return f"end: expected {float(expected):.9f} s, got {float(actual):.9f} s"
    return ""


def check_layer(base: LayerMedia, layer: LayerMedia) -> dict:
    """Check a silent QTRLE layer against prepared video evidence.

    Alpha presence does not establish straight versus premultiplied colors.
    """
    problems = []
    if layer.path.suffix.lower() != ".mov":
        problems.append(f"expected .mov, got {layer.path.suffix!r}")
    if layer.codec != "qtrle" or layer.pixel_format != "argb":
        problems.append(f"expected qtrle/argb, got {layer.codec}/{layer.pixel_format}")
    if layer.has_audio:
        problems.append("expected a silent layer, found audio")
    if base.size != layer.size:
        problems.append(f"resolution: expected {base.size}, got {layer.size}")
    timing = _timing_problem(base, layer)
    if timing:
        problems.append(timing)
    return {
        "layer": str(layer.path),
        "compatible": not problems,
        "resolution_match": base.size == layer.size,
        "timestamps_match": not timing,
        "has_alpha": layer.pixel_format == "argb" if layer.codec == "qtrle" else None,
        "has_audio": layer.has_audio,
        "problems": problems,
    }


class CompositeLayer(BaseModel):
    """Place a full-frame silent QuickTime Animation MOV with straight alpha."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    path: str = Field(min_length=1)
    opacity: float = Field(default=1.0, strict=True, ge=0, le=1)


def composition_graph(layers: list[CompositeLayer], matrix: str, output_range: str) -> str:
    """Blend bottom to top, scaling only alpha before each overlay."""
    if not layers:
        raise ValueError("Expected at least one layer")
    filters = ["[0:V:0]format=rgb24[v0]"]
    for i, layer in enumerate(layers, 1):
        filters.append(f"[{i}:V:0]format=rgba,colorchannelmixer=aa={layer.opacity}[a{i}]")
        filters.append(
            f"[v{i - 1}][a{i}]overlay=format=rgb:alpha=straight:ts_sync_mode=nearest:"
            f"eof_action=pass:repeatlast=0[v{i}]"
        )
    filters.append(f"[v{len(layers)}]scale=out_color_matrix={matrix}:out_range={output_range},"
                   "format=yuv420p[outv]")
    return ";".join(filters)


def render_composite(
    base: LayerMedia, layers: list[tuple[CompositeLayer, Path]], color: dict, target: Path,
) -> list[str]:
    """Render into an unpublished MP4 and verify its presentation clock and audio presence."""
    matrix = color["color_space"]
    if matrix not in (None, "bt709", "smpte170m", "bt470bg"):
        raise ValueError(f"{base.path.name}: unsupported SDR matrix {matrix}")
    warnings = []
    if matrix is None or color["color_range"] is None:
        warnings.append("Missing base matrix or range metadata. Check SDR colors in the export.")
    graph = composition_graph([item for item, _ in layers],
                              "bt709" if matrix == "bt709" else "bt601",
                              "full" if color["color_range"] == "pc" else "limited")
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-n",
           "-copyts", "-i", str(base.path)]
    for _, path in layers:
        cmd.extend(["-i", str(path)])
    cmd.extend([
        "-filter_complex", graph, "-map", "[outv]", "-map", "0:a?", "-c:a", "copy",
        "-fps_mode:v", "passthrough", "-enc_time_base:v", str(base.tick),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
    ])
    for key, arg in (("color_space", "-colorspace"), ("color_range", "-color_range"),
                     ("color_transfer", "-color_trc"), ("color_primaries", "-color_primaries")):
        if color[key]:
            cmd.extend([arg, color[key]])
    cmd.extend(["-movflags", "+faststart", str(target)])
    result = processes.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if result.returncode:
        detail = result.stderr[-1500:].decode("utf-8", errors="replace")
        raise RuntimeError(f"{base.path.name}: MP4 composition with copied audio failed: {detail}")
    rendered = probe_layer_media(target)
    problem = _timing_problem(base, rendered)
    if problem:
        raise ValueError(f"Output timing mismatch: {problem}")
    if rendered.size != base.size or rendered.has_audio != base.has_audio:
        raise ValueError("Export changed video dimensions or audio presence")
    return warnings
