"""Reference helpers that only tests need: catalog evidence images and frame bracketing."""

import hashlib
from bisect import bisect_left
from pathlib import Path
from typing import Sequence

from clipflow.core.contracts.time_map import FrameSelection, _finite, reaches_frame


def save_evidence_image(root, data):
    """Write a sampled JPEG into catalog assets and return its content identity."""
    digest = hashlib.sha256(data).hexdigest()
    path = Path(root).resolve() / "assets" / f"{digest}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"sha256": digest, "image": f"assets/{digest}.jpg"}


def select_frame(timestamps: Sequence[float], target_time: float) -> FrameSelection:
    """Bracket a target between strictly increasing presentation timestamps in seconds."""
    if not _finite(target_time):
        raise ValueError("Target time must be finite.")
    if len(timestamps) == 0:
        raise ValueError("At least one frame timestamp is required.")
    previous = -float("inf")
    for stamp in timestamps:
        if not _finite(stamp) or stamp <= previous:
            raise ValueError("Frame timestamps must be finite and strictly increasing.")
        previous = stamp
    right = bisect_left(timestamps, target_time)
    if right == len(timestamps):
        return FrameSelection(right - 1, right - 1, 0.0)
    if right == 0 or reaches_frame(target_time, timestamps[right]):
        return FrameSelection(right, right, 0.0)
    left = right - 1
    return FrameSelection(left, right, (target_time - timestamps[left]) / (timestamps[right] - timestamps[left]))
