"""Evaluate forward, held and reversed playback across time-remapping keyframes."""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, sqrt, ulp
from operator import attrgetter
from typing import Optional, Tuple


def _segment_index(keys: Sequence, at: float) -> int:
    """Find the segment starting at or before `at` among validated keys, including the final endpoint."""
    return bisect_right(keys, at, 1, len(keys) - 1, key=attrgetter("at")) - 1


def _cubic_bezier(p0: float, p1: float, p2: float, p3: float, u: float) -> float:
    """Evaluate a cubic Bézier coordinate."""
    v = 1.0 - u
    return v**3 * p0 + 3 * v**2 * u * p1 + 3 * v * u**2 * p2 + u**3 * p3


def _solve_normalized(a: float, b: float, position: float) -> float:
    """Find u for an increasing cubic with controls (0, a, 1 - b, 1).

    Args:
        position: Normalized coordinate in [0, 1].

    Returns:
        Approximate parameter. Callers handle exact endpoint values.
    """
    lo, hi = 0.0, 1.0
    for _ in range(53):
        u = (lo + hi) / 2
        value = _cubic_bezier(0, a, 1 - b, 1, u)
        if value == position:
            return u
        if value < position:
            lo = u
        else:
            hi = u
    return u


def _finite(value: float) -> bool:
    return type(value) in (int, float) and isfinite(value)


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
        u = _solve_normalized(x1, x2, position)
        position = _cubic_bezier(0, y1, 1 - y2, 1, u)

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

    def check_bounds(self, source_start: float, source_end: float, duration: float) -> None:
        """Check the source interval and local playback duration in seconds within 1 ms."""
        first = self.keyframes[0]
        last = self.keyframes[-1]
        low, high = self.source_range
        if low == high:  # One held frame only has to lie inside the interval.
            matches = source_start <= low < source_end
        else:
            matches = abs(low - source_start) <= 1e-3 and abs(high - source_end) <= 1e-3
        if abs(first.at) > 1e-3 or abs(last.at - duration) > 1e-3 or not matches:
            raise ValueError(
                "Time map must match clip boundaries: source_start is its lowest source, source_end the highest. "
                f"The map covers source {low:g}-{high:g} and time {first.at:g}-{last.at:g}, the clip "
                f"{source_start:g}-{source_end:g} and 0-{duration:g}."
            )

    @property
    def forward(self) -> bool:
        """Whether source time never decreases."""
        return all(a.source <= b.source for a, b in zip(self.keyframes, self.keyframes[1:]))

    def source_at(self, at: float) -> float:
        """Return source seconds at a clip-local time."""
        keys = self.keyframes
        if not _finite(at) or not keys[0].at <= at <= keys[-1].at:
            raise ValueError("Sample time must be inside the segment.")
        index = _segment_index(keys, at)
        return source_at(keys[index], keys[index + 1], at)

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
