"""Inspect rendered or source video without a scene catalog."""

import math
from fractions import Fraction
from pathlib import Path

from clipflow.application.editing.picture_review import sample_review


def overview_indices(frame_count: int) -> list[int]:
    """Spread up to twelve distinct samples across the render, including both ends."""
    if frame_count < 1:
        raise ValueError("No video frames for overview")
    if frame_count <= 12:
        return list(range(frame_count))
    return [round(i * (frame_count - 1) / 11) for i in range(12)]


def render_overview(video: Path) -> tuple[dict, bytes]:
    """Build one time-labelled JPEG for orientation before detailed review."""
    from clipflow.application.sources.inventory import probe_video
    from clipflow.scenes import create_timed_frame_sheets

    metadata = probe_video(video)
    fps = float(Fraction(metadata["fps"]))
    frames = overview_indices(round(metadata["duration_seconds"] * fps))
    times = [frame / fps for frame in frames]
    sheets = create_timed_frame_sheets(
        str(video), times, column_width=288, columns=min(4, len(frames)),
        labels=[f"{t:.2f} s" for t in times],
    )
    return dict(frame_indices=frames, sampled_times=times, fps=fps), sheets[0]


def inspect_frames(video: Path, timestamps: list[float]) -> dict:
    """Return labelled frame sheets at requested video-relative seconds.

    :returns: Times, nominal frame indices, visual measurements and JPEG sheets in request order.
        Each visual row gives mean luma and change from the previous sample (0–255),
        plus nominal sample time minus requested time in milliseconds.
    """
    from clipflow.scenes import create_timed_frame_sheets, extract_video_metadata

    if not 1 <= len(timestamps) <= 16:
        raise ValueError("Expected 1 to 16 timestamps")

    metadata = extract_video_metadata(str(video))
    if any(not math.isfinite(t) or not 0 <= t < metadata.duration for t in timestamps):
        raise ValueError("Timestamp outside video duration")

    frame_count = round(metadata.duration * metadata.fps)
    frames = [min(round(t * metadata.fps), frame_count - 1) for t in timestamps]
    times = [frame / metadata.fps for frame in frames]
    stats = []
    sheets = create_timed_frame_sheets(
        str(video),
        times,
        sample_stats=stats,
        column_width=640,
        columns=2,
        per_sheet=4,
        labels=[f"#{frame}  {time:.4f} s" for frame, time in zip(frames, times)],
    )
    for row, actual, requested in zip(stats, times, timestamps):
        row["sample_offset_ms"] = round((actual - requested) * 1000, 3)
    return {
        "fps": metadata.fps,
        "requested_times": timestamps,
        "frame_indices": frames,
        "sampled_times": times,
        "visual": stats,
        **sample_review(stats, times, adjacent=all(b == a + 1 for a, b in zip(frames, frames[1:]))),
        "sheets": sheets,
    }
