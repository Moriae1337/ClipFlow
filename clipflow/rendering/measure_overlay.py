"""Measure sampled ASS animation masks in frame coordinates."""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple, Optional

from clipflow.rendering.font_diagnostics import font_diagnostics
from clipflow.rendering.shared_fonts import ass_fonts

_RESOLUTION = re.compile(r"(?im)^[ \t]*PlayRes([XY]):[ \t]*(\d+)[ \t]*\r?$")
_POSITION = re.compile(r"\\(pos|org|move|i?clip)\(([^()]*)\)")
_BOX = re.compile(r" x1:(\d+) x2:(\d+) y1:(\d+) y2:(\d+)")


class _Probe(NamedTuple):
    """Alpha bounds and crop hashes keyed by ASS milliseconds."""

    boxes: dict[int, Optional[dict]]
    hashes: dict[int, bytes]
    diagnostics: dict


def _expanded(script: str) -> Optional[str]:
    """Add half a script canvas per side, preserving coordinates and wrap margins."""
    axes = {axis.upper(): int(n) for axis, n in _RESOLUTION.findall(script) if len(n) <= 6}
    if len(axes) != 2 or any(n <= 0 or n % 2 for n in axes.values()):
        return None
    if re.search(r"(?im)^\s*LayoutRes[XY]:", script):
        return None
    dx, dy = axes["X"] // 2, axes["Y"] // 2

    def translate(match: re.Match) -> str:
        tag, args = match.groups()
        values = args.split(",")
        offsets = (dx, dy) if tag in ("pos", "org") else (dx, dy, dx, dy)
        valid_counts = (4, 6) if tag == "move" else (len(offsets),)
        if len(values) not in valid_counts:
            raise ValueError("Unsupported coordinates")
        for i, offset in enumerate(offsets):
            value = float(values[i]) + offset
            if not math.isfinite(value):
                raise ValueError("Invalid coordinate")
            values[i] = f"{value:.12g}"
        return f"\\{tag}({','.join(values)})"

    script = _RESOLUTION.sub(lambda m: f"PlayRes{m[1].upper()}: {int(m[2]) * 2}", script)
    lines = []
    fields: list[str] = []
    for line in script.splitlines():
        key, _, body = line.partition(":")
        kind = key.strip().lower()
        if line.lstrip().startswith("["):
            fields = []
        if kind == "format":
            fields = [s.strip().lower() for s in body.split(",")]
        if kind in ("style", "dialogue"):
            parts = body.split(",", len(fields) - 1)
            if not fields or len(parts) != len(fields):
                return None
            try:
                for margin, pad in (("marginl", dx), ("marginr", dx), ("marginv", dy)):
                    i = fields.index(margin)
                    value = int(parts[i].strip() or "0")
                    # Zero event margins inherit the already translated style.
                    if value or kind == "style":
                        parts[i] = str(value + pad)
                if kind == "dialogue":
                    if "effect" in fields and parts[fields.index("effect")].strip():
                        return None
                    i = fields.index("text")
                    parts[i] = re.sub(r"\{[^{}]*\}", lambda m: _POSITION.sub(translate, m[0]), parts[i])
            except ValueError:
                return None
            line = key + ":" + ",".join(parts)
        lines.append(line)
    return "\n".join(lines) + "\n"


def _probe(work: Path, name: str, times: list[int], width: int, height: int, pad: bool) -> _Probe:
    """Read alpha bounds and hash the original frame area at exact millisecond PTS."""
    x, y = (width // 2, height // 2) if pad else (0, 0)
    pts = str(times[-1])
    for i in reversed(range(len(times) - 1)):
        pts = f"if(eq(N,{i}),{times[i]},{pts})"
    graph = (
        f"trim=end_frame={len(times)},setpts='{pts}',ass={name}{ass_fonts()}:alpha=1,"
        f"alphaextract,bbox=min_val=0,crop={width}:{height}:{x}:{y}"
    )
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-nostdin",
            "-loglevel",
            "info",
            "-filter_threads",
            "1",
            "-f",
            "lavfi",
            "-i",
            f"color=black@0:s={width + 2 * x}x{height + 2 * y}:r=1000,format=rgba",
            "-vf",
            graph,
            "-fps_mode",
            "passthrough",
            "-f",
            "framehash",
            "-",
        ],
        cwd=work,
        capture_output=True,
        timeout=60,
    )
    log = result.stderr.decode("utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"ASS measurement failed: {log[-1000:]}")
    hashes = [s.rsplit(b",", 1)[-1].strip() for s in result.stdout.splitlines() if s.startswith(b"0,")]
    boxes: dict[int, Optional[dict]] = {}
    for line in log.splitlines():
        if not line.startswith("[Parsed_bbox_"):
            continue
        stamp = re.search(r" pts:(\d+) ", line)
        if not stamp:
            continue
        ms = int(stamp[1])
        box = _BOX.search(line)
        if box:
            left, right, top, bottom = map(int, box.groups())
            boxes[ms] = dict(left=left - x, top=top - y, right=right + 1 - x, bottom=bottom + 1 - y)
        elif " x1:" not in line:
            boxes[ms] = None
    if list(boxes) != times or len(hashes) != len(times):
        raise RuntimeError("FFmpeg did not report all requested ASS sample times")
    return _Probe(boxes, dict(zip(times, hashes)), font_diagnostics(log.splitlines()))


def _sample(ms: int, native: _Probe, expanded: Optional[_Probe], width: int, height: int) -> dict:
    """Only infer overflow when the expanded mask agrees with the entire native crop."""
    visible = native.boxes[ms]
    row = dict(
        sampled_ms=ms,
        visible_bounds=visible,
        bounds=None,
        clipped=None,
        overflow_left=None,
        overflow_right=None,
        overflow_top=None,
        overflow_bottom=None,
    )
    if expanded is None:
        return dict(row, status="visible_only")
    if native.hashes[ms] != expanded.hashes[ms]:
        return dict(row, status="layout_mismatch")
    bounds = expanded.boxes[ms]
    if not bounds:
        return dict(row, status="empty")
    overflow = {
        "overflow_left": max(0, -bounds["left"]),
        "overflow_right": max(0, bounds["right"] - width),
        "overflow_top": max(0, -bounds["top"]),
        "overflow_bottom": max(0, bounds["bottom"] - height),
    }
    if (
        max(overflow["overflow_left"], overflow["overflow_right"]) >= width // 2
        or max(overflow["overflow_top"], overflow["overflow_bottom"]) >= height // 2
    ):
        return dict(row, status="padding_limit", clipped=True)
    return dict(row, status="measured", bounds=bounds, clipped=any(overflow.values()), **overflow)


def measure_overlay(overlay: Path, timestamps: list[float], width: int, height: int) -> dict:
    """Measure nonzero alpha across all active ASS layers at 1–16 script times.

    :param timestamps: Seconds on the ASS clock, rounded to milliseconds.
    :returns: Samples in input order with exclusive right and bottom edges in output pixels.
    """
    if overlay.suffix.lower() != ".ass":
        raise ValueError("Expected an ASS overlay")
    if not 1 <= len(timestamps) <= 16 or any(not 0 <= t <= 2147483 for t in timestamps):
        raise ValueError("Expected 1 to 16 timestamps from 0 to 2147483 seconds")
    if not (1 <= width <= 8192 and 1 <= height <= 8192 and width * height <= 4096 * 2160):
        raise ValueError("Expected positive dimensions up to 8192 per side and 4096x2160 pixels total")
    requested = [round(t * 1000) for t in timestamps]
    times = sorted(set(requested))
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        data = overlay.read_bytes()
        (work / "original.ass").write_bytes(data)
        native = _probe(work, "original.ass", times, width, height, False)
        expanded = None
        if width % 2 == height % 2 == 0:
            try:
                script = _expanded(data.decode("utf-8-sig"))
            except UnicodeDecodeError:
                script = None
            if script:
                (work / "expanded.ass").write_text(script, encoding="utf-8")
                expanded = _probe(work, "expanded.ass", times, width, height, True)
    return {
        "width": width,
        "height": height,
        "samples": [
            dict(time=t, **_sample(ms, native, expanded, width, height))
            for t, ms in zip(timestamps, requested)
        ],
        "font_diagnostics": native.diagnostics,
    }
