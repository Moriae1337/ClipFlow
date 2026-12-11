"""Inspect rendered or source video without a scene catalog."""

import math
from pathlib import Path


def inspect_frames(video: Path, timestamps: list[float]) -> dict:
    """Return labelled frame sheets at requested video-relative seconds.

    :returns: Requested times, nominal frame indices and times, and JPEG sheets in request order.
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
    sheets = create_timed_frame_sheets(
        str(video),
        times,
        column_width=640,
        columns=2,
        per_sheet=4,
        labels=[f"#{frame}  {time:.4f} s" for frame, time in zip(frames, times)],
    )
    return {
        "fps": metadata.fps,
        "requested_times": timestamps,
        "frame_indices": frames,
        "sampled_times": times,
        "sheets": sheets,
    }
