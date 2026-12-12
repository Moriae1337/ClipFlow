"""Composite previously synchronized straight-alpha overlays on an SDR video."""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from clipflow.rendering.layer_compatibility import LayerMedia, _timing_problem, probe_layer_media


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
    result = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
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
