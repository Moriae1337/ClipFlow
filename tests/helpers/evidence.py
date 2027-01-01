"""Reference media helpers for timing and Live tests."""

from bisect import bisect_left
from typing import Sequence

from clipflow.core.contracts.time_map import _finite, reaches_frame


def select_frame(timestamps: Sequence[float], target_time: float) -> int:
    """Return the index of the frame held at the target time in seconds."""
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
    if right < len(timestamps) and reaches_frame(target_time, timestamps[right]):
        return right
    return max(0, right - 1)


def minimal_mp4(tag: bytes) -> bytes:
    """The smallest file the Live folder accepts as a finished MP4."""
    return b"\0\0\0\x08ftyp" + b"\0\0\0\x08moov" + (8 + len(tag)).to_bytes(4, "big") + b"mdat" + tag


def make_movie(path, color=(60, 180, 230)):
    import av
    import numpy as np

    with av.open(str(path), "w") as stream:
        track = stream.add_stream("libx264", rate=24)
        track.width, track.height = 320, 180
        for i in range(96):
            image = np.zeros((180, 320, 3), np.uint8)
            image[60:110, i * 2 : i * 2 + 50] = color
            stream.mux(track.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        stream.mux(track.encode())
