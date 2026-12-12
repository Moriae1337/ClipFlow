"""Conservative repeat candidates from consecutive full-frame thumbnails."""

from typing import Iterable, Tuple

import numpy as np

from clipflow.scenes.refinement.frame_similarity import measure_frame_similarity

SIZE = (320, 180)
MAX_RUNS = 20


def peak_block_change(first: np.ndarray, second: np.ndarray) -> float:
    """Return the largest mean channel difference over sliding 5x5 blocks."""
    import cv2

    diff = cv2.absdiff(first, second)
    # Slide the window so small changes across block boundaries stay together.
    return float(cv2.boxFilter(diff, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_CONSTANT).max())


def looks_repeated(anchor: np.ndarray, frame: np.ndarray) -> bool:
    """Compare a frame against the start of its run to limit accumulated drift."""
    metrics = measure_frame_similarity(anchor, frame)
    if metrics.mean_difference > 0.5 or metrics.changed_ratio > 0.001:
        return False
    return peak_block_change(anchor, frame) <= 2.0


def repeated_frame_report(samples: Iterable[Tuple[float, np.ndarray]]) -> dict:
    """Summarize consecutive similar frames without changing source timing.

    :param samples: Increasing source seconds and 320x180 uint8 BGR frames.
    :returns: Longest candidate runs with inclusive first and last source timestamps.
    :raises ValueError: If timestamps are missing or unordered, or frames are invalid.
    """
    anchor = None
    first = last = 0.0
    count = length = 0
    runs = []

    def finish():
        if length >= 2:
            runs.append(dict(first=round(first, 6), last=round(last, 6), frames=length))

    for timestamp, frame in samples:
        if not np.isfinite(timestamp) or timestamp < 0 or (count and timestamp <= last):
            raise ValueError("Expected increasing source timestamps")
        if frame.shape != (SIZE[1], SIZE[0], 3) or frame.dtype != np.uint8:
            raise ValueError("Expected 320x180 uint8 BGR frames")
        if anchor is None or not looks_repeated(anchor, frame):
            finish()
            anchor, first, length = frame.copy(), timestamp, 0
        last = timestamp
        length += 1
        count += 1
    if count < 2:
        raise ValueError("Need at least two decoded frames to compare")
    finish()
    longest = sorted(runs, key=lambda r: -r["frames"])[:MAX_RUNS]
    return dict(
        frames_checked=count,
        candidate_repeats=sum(r["frames"] - 1 for r in runs),
        run_count=len(runs),
        omitted_runs=len(runs) - len(longest),
        runs=sorted(longest, key=lambda r: r["first"]),
    )
