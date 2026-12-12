"""Build FFmpeg filter graphs for visual overlays."""

from __future__ import annotations

import math


def build_overlay_filter(
    kind: str,
    start: float = 0.0,
    height: int | None = None,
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
            "[0:v:0]settb=AVTB,"
            f"setpts=PTS+{start:.9f}/TB,"
            "ass=overlay.ass,"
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
