"""Stream source frames for clip-local time remapping."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from math import floor, isfinite
from typing import TYPE_CHECKING, Iterator

from clipflow.rendering.source_clock import SourceVideoClock

if TYPE_CHECKING:
    from av import VideoFrame


@dataclass(frozen=True)
class DecodedFrame:
    """A decoded frame with its video-relative timestamp in seconds."""

    timestamp: float
    frame: "VideoFrame"


def decode_frames(
    path: str,
    start: float,
    end: float,
    clock: SourceVideoClock,
) -> Iterator[DecodedFrame]:
    """Decode a video-relative interval in presentation order.

    Include the last frame before start and first at or after end when available.
    Times are in seconds. Close the iterator when stopping early.
    :raises ValueError: If the interval or presentation timestamps are invalid.
    """
    if not all(type(t) in (int, float) and isfinite(t) for t in (start, end)) or not 0 <= start < end:
        raise ValueError("Expected finite video times with 0 <= start < end.")

    try:
        import av
    except ImportError as exc:
        raise RuntimeError("Time remapping requires PyAV. Install clipflow[retiming].") from exc

    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError("Source has no video stream.")
        stream = container.streams.video[0]
        if not stream.time_base or stream.time_base <= 0:
            raise ValueError("Missing or invalid video stream time base.")
        # A keyframe's decode timestamp can precede its presentation timestamp.
        # Back up further if the first presented frame misses the left neighbor.
        offset = Fraction(str(start))
        margin = Fraction(1, 4)
        while True:
            seek_from = max(0, offset - margin)
            if start > 0:
                seek_timestamp = floor((clock.start_timestamp + seek_from) / stream.time_base)
                container.seek(seek_timestamp, stream=stream, backward=True)
            frames = container.decode(stream)
            first = next(frames, None)
            if first is not None:
                first_time = _timestamp(first, clock)
                if not seek_from or first_time < start:
                    break
            if not seek_from:
                raise ValueError("No video frames decoded for the requested interval.")
            margin *= 2

        previous = None
        last_time = None
        for frame in chain((first,), frames):
            timestamp = _timestamp(frame, clock)
            if last_time is not None and timestamp <= last_time:
                raise ValueError("Frame timestamps must be finite and strictly increasing.")
            last_time = timestamp
            current = DecodedFrame(timestamp, frame)
            if timestamp < start:
                previous = current
                continue
            if previous is not None:
                yield previous
                previous = None
            yield current
            if timestamp >= end:
                return

        if previous is not None:
            yield previous


def _timestamp(frame: "VideoFrame", clock: SourceVideoClock) -> float:
    """Convert frame PTS to seconds relative to the selected video origin."""
    if frame.pts is None or not frame.time_base or frame.time_base <= 0:
        raise ValueError("Missing or invalid frame timestamp.")
    timestamp = float(frame.pts * frame.time_base - clock.start_timestamp)
    if not isfinite(timestamp):
        raise ValueError("Frame timestamp must be finite.")
    return timestamp
