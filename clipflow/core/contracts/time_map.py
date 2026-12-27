"""Evaluate forward, held and reversed playback across time-remapping keyframes."""

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite, sqrt, ulp
from typing import Optional, Tuple

from clipflow.core.contracts.scalar_curve import cubic_bezier as _bezier
from clipflow.core.contracts.scalar_curve import solve_normalized as _solve_bezier


def _finite(value: float) -> bool:
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class FrameSelection:
    """Identify zero-based source frames and the fraction toward the right frame."""

    left: int
    right: int
    alpha: float


def reaches_frame(target: float, timestamp: float) -> bool:
    """Allow two floating-point steps of rounding from curve sampling in seconds."""
    return timestamp <= target or timestamp - target <= 2 * ulp(timestamp)


# The tool schema shows this docstring to the agent, so its text stays as it is.
@dataclass(frozen=True)
class TimeHandle:
    """Control playback speed and temporal influence.

    :ivar speed: Source seconds per second of playback in the segment's own direction. 0 eases to a stop.
    :ivar influence: Percentage of the segment's timeline duration.
    """

    speed: float
    influence: float = 100.0 / 3.0

    def __post_init__(self) -> None:
        if not _finite(self.speed) or self.speed < 0:
            raise ValueError("Handle speed must be finite and nonnegative. Reverse with a lower source at the next key.")
        if not _finite(self.influence) or not 0.1 <= self.influence <= 100:
            raise ValueError("Handle influence must be between 0.1 and 100 percent.")


@dataclass(frozen=True)
class TimeKeyframe:
    """Map clip-local time to source video time, both in seconds."""

    at: float
    source: float
    incoming: Optional[TimeHandle] = None
    outgoing: Optional[TimeHandle] = None

    def __post_init__(self) -> None:
        if not _finite(self.at) or self.at < 0 or not _finite(self.source) or self.source < 0:
            raise ValueError("Keyframe times must be finite and nonnegative.")
        for handle in (self.incoming, self.outgoing):
            if handle is not None and not isinstance(handle, TimeHandle):
                raise ValueError("Expected a TimeHandle or None.")


def _reach(handle: Optional[TimeHandle], average_speed: float) -> Tuple[float, float]:
    """Return nonnegative handle lengths as fractions of each axis."""
    if handle is None:
        return 1 / 3, 1 / 3
    x = handle.influence / 100
    return x, x * handle.speed / average_speed


def _check_forward(a: float, b: float) -> None:
    """Require a positive derivative inside a normalized axis. It may be zero at the keys."""
    # With r = u / (1 - u), the derivative has the sign of
    # a + 2*(1 - a - b)*r + b*r**2. Crossing handles alone are safe.
    if not (isfinite(a) and isfinite(b) and a >= 0 and b >= 0):
        raise ValueError("Invalid handle length.")
    if min(a, b) == 0:
        if max(a, b) <= 1:
            return
    elif a + b < 2 and 1 - a - b > -sqrt(a * b):
        return
    raise ValueError("Time map must not stop or turn between two keys. Put a key where it stops or turns.")


def _controls(left: TimeKeyframe, right: TimeKeyframe, speed: float) -> Tuple[float, float, float, float]:
    """Return normalized handle lengths in timeline and source order."""
    if not isfinite(speed) or speed <= 0:
        raise ValueError("Segment speed is outside the supported numeric range.")
    x1, y1 = _reach(left.outgoing, speed)
    x2, y2 = _reach(right.incoming, speed)
    _check_forward(x1, x2)
    _check_forward(y1, y2)
    return x1, x2, y1, y2


def source_at(left: TimeKeyframe, right: TimeKeyframe, at: float) -> float:
    """Return source seconds at a clip-local time between two keyframes.

    A missing handle follows the segment's average speed at one-third influence.
    A lower source at the right key plays backward, an equal one holds the frame.

    Raises:
        ValueError: If playback time does not increase or the time lies outside the segment.
    """
    duration = right.at - left.at
    span = right.source - left.source
    if duration <= 0:
        raise ValueError("Keyframe playback times must increase.")
    if not _finite(at) or not left.at <= at <= right.at:
        raise ValueError("Sample time must be inside the segment.")

    if span == 0:
        if any(handle is not None and handle.speed for handle in (left.outgoing, right.incoming)):
            raise ValueError("Handles of a held segment need speed 0.")
        return left.source

    position = (at - left.at) / duration
    if left.outgoing is not None or right.incoming is not None:
        x1, x2, y1, y2 = _controls(left, right, abs(span) / duration)
        # Influence changes timeline coordinates, so u is not elapsed time.
        u = _solve_bezier(x1, x2, position)
        position = _bezier(0, y1, 1 - y2, 1, u)

    if at == left.at:
        return left.source
    if at == right.at:
        return right.source
    return left.source + position * span


@dataclass(frozen=True)
class TimeMap:
    """Map clip-local playback time to source time."""

    keyframes: Tuple[TimeKeyframe, ...]

    def __post_init__(self) -> None:
        if len(self.keyframes) < 2:
            raise ValueError("At least two keyframes are required.")

        for left, right in zip(self.keyframes, self.keyframes[1:]):
            source_at(left, right, left.at)

    @property
    def source_range(self) -> Tuple[float, float]:
        """Return the lowest and highest source seconds. Keys are the extremes of every segment."""
        sources = [key.source for key in self.keyframes]
        return min(sources), max(sources)

    @property
    def forward(self) -> bool:
        """Whether source time never decreases."""
        return all(a.source <= b.source for a, b in zip(self.keyframes, self.keyframes[1:]))

    def _segment(self, times: Tuple[float, ...], value: float) -> Tuple[TimeKeyframe, TimeKeyframe]:
        """Return the keys around a value: the segment after a key, or before the last one."""
        if not _finite(value) or not times[0] <= value <= times[-1]:
            raise ValueError("Sample time must be inside the segment.")
        index = bisect_right(times, value) - 1
        index = max(0, min(index, len(times) - 2))
        return self.keyframes[index], self.keyframes[index + 1]

    def source_at(self, at: float) -> float:
        """Return source seconds at a clip-local time."""
        left, right = self._segment(tuple(k.at for k in self.keyframes), at)
        return source_at(left, right, at)

    def timeline_at(self, source: float) -> float:
        """Return the first clip-local playback second that shows a source time in seconds."""
        low, high = self.source_range
        if not _finite(source) or not low <= source <= high:
            raise ValueError("Sample time must be inside the segment.")
        left, right = next((a, b) for a, b in zip(self.keyframes, self.keyframes[1:])
                           if min(a.source, b.source) <= source <= max(a.source, b.source))
        if source == left.source:
            return left.at
        if source == right.source:
            return right.at
        duration = right.at - left.at
        span = right.source - left.source
        position = (source - left.source) / span
        if left.outgoing is not None or right.incoming is not None:
            x1, x2, y1, y2 = _controls(left, right, abs(span) / duration)
            u = _solve_bezier(y1, y2, position)
            position = _bezier(0, x1, 1 - x2, 1, u)
        return left.at + position * duration

    def sample_frames(self, frame_count: int) -> Tuple[float, ...]:
        """Return source seconds for an exact output frame budget.

        Sample the clip-local interval including its start and excluding its end.

        Raises:
            ValueError: If the frame count is not a positive integer.
        """
        if type(frame_count) is not int or frame_count <= 0:
            raise ValueError("Frame count must be a positive integer.")

        start = self.keyframes[0].at
        end = self.keyframes[-1].at
        duration = end - start
        return tuple(self.source_at(start + duration * (i / frame_count)) for i in range(frame_count))
