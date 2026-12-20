"""Build and render FFmpeg visual overlays."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Optional

from clipflow.rendering.font_diagnostics import font_diagnostics
from clipflow.rendering.shared_fonts import ass_fonts


def build_overlay_filter(
    kind: str,
    start: float = 0.0,
    height: Optional[int] = None,
) -> str:
    """Build a video filter graph for a prepared overlay.

    :param start: Preview offset in original video seconds.
    :param height: Optional output height in pixels.
    """
    if not math.isfinite(start) or start < 0:
        raise ValueError("Invalid preview start")

    if height is not None and (
        type(height) is not int or height <= 0 or height % 2
    ):
        raise ValueError("Height must be a positive even integer")

    if kind == "ass":
        graph = (
            f"[0:v:0]setpts=PTS+{start:.9f}/TB,"
            f"ass=overlay.ass{ass_fonts()},"
            f"setpts=PTS-{start:.9f}/TB"
        )

    elif kind == "png":
        graph = (
            "[0:v:0][1:v:0]"
            "overlay=x=(W-w)/2:y=(H-h)/2:eof_action=repeat"
        )

    else:
        raise ValueError(f"Unsupported overlay type: {kind}")

    if height is not None:
        graph += f",scale=-2:{height}"

    return graph + "[outv]"


@lru_cache(maxsize=1)
def _alpha_tag(ffmpeg: str) -> str:
    """Older FFmpeg builds unpremultiply without the setparams alpha metadata."""
    help_text = subprocess.run(
        [ffmpeg, "-hide_banner", "-h", "filter=setparams"],
        capture_output=True, check=True, timeout=10,
    )
    return "setparams=alpha_mode=premultiplied," if b"alpha_mode" in help_text.stdout + help_text.stderr else ""


def _layer_filter(kind: str) -> str:
    """Keep the input frame clock and discard all source pixels."""
    if kind == "png":
        return (
            "[0:v:0]format=rgba,lutrgb=r=0:g=0:b=0:a=0[bg];"
            "[bg][1:v:0]overlay=x=(W-w)/2:y=(H-h)/2:format=rgb:alpha=straight:"
            "eof_action=repeat,format=argb[outv]"
        )
    if kind != "ass":
        raise ValueError("Unsupported overlay type")
    fonts = ass_fonts()
    # Direct ASS alpha can square partial opacity. White minus black gives
    # transmittance, even for black glyphs, shadows and overlapping events.
    return (
        "[0:v:0]format=gbrp,lutrgb=r=0:g=0:b=0,split[bg][inv];"
        f"[bg]ass=overlay.ass{fonts},split[rgb][dark];"
        f"[inv]negate,ass=overlay.ass{fonts},extractplanes=g[light];"
        "[dark]extractplanes=g[black];"
        "[light][black]blend=all_mode=difference,negate[mask];"
        f"[rgb][mask]alphamerge,format=gbrap,{_alpha_tag(shutil.which('ffmpeg') or 'ffmpeg')}"
        "unpremultiply=inplace=1:planes=7,format=argb[outv]"
    )


def _rgb_script(script: str) -> str:
    """Keep authored RGB colors on the two full-range ASS canvases."""
    script = re.sub(r"(?im)^[ \t]*YCbCr Matrix[ \t]*:.*$", "", script)
    return re.sub(r"(?im)^[ \t]*\[Script Info\][ \t]*$", "[Script Info]\nYCbCr Matrix: None",
                  script, count=1)


def render_overlay(
    video: Path,
    overlay: Path,
    output: Path,
    *,
    start: float = 0.0,
    end: Optional[float] = None,
    height: Optional[int] = None,
    transparent: bool = False,
) -> Path:
    """Render a visual overlay over a video-relative time range.

    :param start: Seconds from the start of the video, also used for the ASS clock.
    :param end: Exclusive end in video seconds, or the end of the file when omitted.
    :param transparent: Export a silent, full-length straight-alpha MOV without resizing.
    :returns: Absolute path to the new video.
    :raises FileExistsError: The destination already exists.
    """
    path, _ = render_overlay_with_diagnostics(
        video, overlay, output, start=start, end=end, height=height, transparent=transparent,
    )
    return path


def render_overlay_with_diagnostics(
    video: Path,
    overlay: Path,
    output: Path,
    *,
    start: float = 0.0,
    end: Optional[float] = None,
    height: Optional[int] = None,
    transparent: bool = False,
) -> tuple[Path, Optional[dict]]:
    """Render once and return the MP4 path and observed ASS font choices, or None for PNG."""
    video = video.resolve(strict=True)
    overlay = overlay.resolve(strict=True)
    output = output.resolve()

    if output.exists():
        raise FileExistsError(output)

    if transparent:
        if output.suffix.lower() != ".mov":
            raise ValueError("Expected a MOV output")
        if start != 0 or end is not None or height is not None:
            raise ValueError("Transparent layers require the full video at its original size")
    elif output.suffix.lower() != ".mp4":
        raise ValueError("Expected an MP4 output")

    if end is not None and (not math.isfinite(end) or end <= start):
        raise ValueError("Invalid preview end")

    kind = overlay.suffix.lower().lstrip(".")
    graph = _layer_filter(kind) if transparent else build_overlay_filter(kind, start, height)

    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory)
        temporary = work / ("layer.mov" if transparent else "render.mp4")

        command = [
            "ffmpeg", "-hide_banner", "-nostats", "-v", "info" if kind == "ass" else "error", "-nostdin", "-n",
            "-ss", str(start),
        ]
        if end is not None:
            command.extend(["-t", str(end - start)])

        command.extend(["-i", str(video)])
        if kind == "ass":
            if transparent:
                script = _rgb_script(overlay.read_text(encoding="utf-8-sig"))
                (work / "overlay.ass").write_text(script, encoding="utf-8")
            else:
                shutil.copyfile(overlay, work / "overlay.ass")
        else:
            command.extend(["-i", str(overlay)])

        command.extend(["-filter_complex", graph, "-map", "[outv]"])
        if transparent:
            command.extend([
                "-an", "-map_metadata", "-1", "-map_chapters", "-1", "-fps_mode", "passthrough",
                "-c:v", "qtrle", "-pix_fmt", "argb",
            ])
        else:
            command.extend([
                "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            ])
        command.extend(["-movflags", "+faststart", str(temporary)])

        # A missing glyph can be logged for every frame. Keep stderr off the Python heap.
        diagnostics = None
        with tempfile.TemporaryFile(dir=work) as log:
            result = subprocess.run(
                command, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
            )
            if result.returncode:
                log.seek(max(0, log.tell() - 4096))
                raise RuntimeError(log.read().decode("utf-8", errors="replace").strip())
            if kind == "ass":
                log.seek(0)
                diagnostics = font_diagnostics(
                    line.decode("utf-8", errors="replace") for line in log if line.startswith(b"[Parsed_ass_")
                )
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("FFmpeg produced no video")

        with temporary.open("rb") as source, output.open("xb") as target:
            shutil.copyfileobj(source, target)

    return output, diagnostics
