"""Measure repeated source frames without decoding more than the requested interval."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np

CHANGED_PIXEL_LEVELS = 8  # A pixel changed when one of its channels differs by more than this.


@dataclass(frozen=True)
class FrameSimilarity:
    """Pixel differences between two equally sized BGR frames."""

    mean_difference: float
    changed_ratio: float


def measure_frame_similarity(
    first: np.ndarray,
    second: np.ndarray,
) -> FrameSimilarity:
    """Measure absolute pixel changes between two BGR frames.

    Raises:
        ValueError: If frames are invalid.
    """
    import cv2

    if (
        first.shape != second.shape
        or first.ndim != 3
        or first.shape[2] != 3
        or first.size == 0
        or first.dtype != np.uint8
        or second.dtype != np.uint8
    ):
        raise ValueError("Expected matching nonempty uint8 BGR frames.")

    difference = cv2.absdiff(first, second)
    changed = difference.max(axis=2) > CHANGED_PIXEL_LEVELS

    return FrameSimilarity(
        mean_difference=float(difference.mean()),
        changed_ratio=float(changed.mean()),
    )


SIZE = (320, 180)
MAX_RUNS = 20


def peak_block_change(first: np.ndarray, second: np.ndarray) -> float:
    """Return the largest mean channel difference over sliding 5x5 blocks."""
    import cv2

    diff = cv2.absdiff(first, second)
    # Slide the window so small changes across block boundaries stay together.
    return float(np.max(cv2.boxFilter(diff, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_CONSTANT)))


def looks_repeated(anchor: np.ndarray, frame: np.ndarray) -> bool:
    """Compare a frame against the start of its run to limit accumulated drift."""
    metrics = measure_frame_similarity(anchor, frame)
    if metrics.mean_difference > 0.5 or metrics.changed_ratio > 0.001:
        return False
    return peak_block_change(anchor, frame) <= 2.0


def repeated_frame_report(samples: Iterable[Tuple[float, np.ndarray]]) -> dict:
    """Summarize consecutive similar frames without changing source timing.

    Args:
        samples: Increasing source seconds and 320x180 uint8 BGR frames.

    Returns:
        Longest candidate runs with inclusive first and last source timestamps.

    Raises:
        ValueError: If timestamps are missing or unordered, or frames are invalid.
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


def inspect_repeated_frames(path: str, start: float, end: float, *, observe=None, observe_frame=None) -> dict:
    """Measure full frames with source timestamps in the half-open interval [start, end).

    Args:
        observe: Receives each source second and its 320x180 frame.
        observe_frame: Receives each source second and its full frame, to spare a second decode.

    Raises:
        ValueError: For ranges over 30 seconds, unsupported clocks or incomplete reads.
    """
    import cv2

    if not 0 <= start < end or end - start > 30:
        raise ValueError("Choose up to 30 source seconds to inspect repeats")
    cap = cv2.VideoCapture(str(Path(path)))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open source for repeat inspection")
        if start > 0.25 and not cap.set(cv2.CAP_PROP_POS_MSEC, (start - 0.25) * 1000):
            raise ValueError("Cannot seek to repeat inspection range")

        def samples():
            previous = None
            for _ in range(4096):
                ok, frame = cap.read()
                if not ok:
                    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    if total <= 0 or cap.get(cv2.CAP_PROP_POS_FRAMES) < total:
                        raise ValueError("Incomplete repeat inspection")
                    return
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not math.isfinite(timestamp) or (previous is not None and timestamp <= previous):
                    raise ValueError("Cannot verify source frame timestamps")
                if previous is None and start > 0.25 and timestamp > start:
                    raise ValueError("Source seek missed the requested start")
                previous = timestamp
                if timestamp >= end:
                    return
                if timestamp >= start:
                    if observe_frame is not None:
                        observe_frame(timestamp, frame)
                    thumb = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
                    if observe is not None:
                        observe(timestamp, thumb)
                    yield timestamp, thumb
            raise ValueError("Too many frames for repeat inspection; choose a shorter range")

        return repeated_frame_report(samples())
    finally:
        cap.release()
