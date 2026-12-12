"""Decode consecutive video frames only for requested repeat inspections."""

import math
from pathlib import Path

from clipflow.scenes.refinement.repeated_frames import SIZE, repeated_frame_report


def inspect_repeated_frames(path: str, start: float, end: float, *, observe=None) -> dict:
    """Measure full frames with source timestamps in the half-open interval [start, end).

    :raises ValueError: For ranges over 30 seconds, unsupported clocks or incomplete reads.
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
                    thumb = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
                    if observe is not None:
                        observe(timestamp, thumb)
                    yield timestamp, thumb
            raise ValueError("Too many frames for repeat inspection; choose a shorter range")

        return repeated_frame_report(samples())
    finally:
        cap.release()
