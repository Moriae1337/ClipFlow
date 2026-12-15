"""Evaluate forward playback across time-remapping keyframes."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from math import isfinite, sqrt, ulp
from typing import Literal, Optional, Sequence, Tuple

from clipflow.contracts.bezier import cubic_bezier as _bezier
from clipflow.contracts.bezier import normalized_derivative as _bezier_derivative
from clipflow.contracts.bezier import solve_normalized as _solve_bezier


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


def select_frame(timestamps: Sequence[float], target_time: float) -> FrameSelection:
    """Bracket a target using presentation timestamps on the same time axis in seconds.

    Exact matches and targets beyond either edge select one frame with zero alpha.
    :raises ValueError: For empty, non-increasing or non-finite input.
    """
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
    alpha = (target_time - timestamps[left]) / (timestamps[right] - timestamps[left])
    return FrameSelection(left, right, alpha)


@dataclass(frozen=True)
class TimeHandle:
    """Control playback speed and temporal influence.

    :ivar speed: Source seconds per second of playback.
    :ivar influence: Percentage of the segment's timeline duration.
    """

    speed: float
    influence: float = 100.0 / 3.0

    def __post_init__(self) -> None:
        if not _finite(self.speed) or self.speed <= 0:
            raise ValueError("Handle speed must be finite and positive.")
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
    """Return positive handle lengths as fractions of each axis."""
    if handle is None:
        return 1 / 3, 1 / 3
    x = handle.influence / 100
    return x, x * handle.speed / average_speed


def _check_forward(a: float, b: float) -> None:
    """Require a positive derivative everywhere on a normalized axis."""
    # With r = u / (1 - u), the derivative has the sign of
    # a + 2*(1 - a - b)*r + b*r**2. Crossing handles alone are safe.
    if not (isfinite(a) and isfinite(b) and a > 0 and b > 0):
        raise ValueError("Invalid handle length.")
    if a + b >= 2 or 1 - a - b <= -sqrt(a * b):
        raise ValueError("Time map must not stop or reverse within a segment.")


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
    :raises ValueError: If the segment is not forward or the time lies outside it.
    """
    duration = right.at - left.at
    span = right.source - left.source
    if duration <= 0 or span <= 0:
        raise ValueError("Timeline and source times must both increase.")
    if not _finite(at) or not left.at <= at <= right.at:
        raise ValueError("Sample time must be inside the segment.")

    position = (at - left.at) / duration
    if left.outgoing is not None or right.incoming is not None:
        x1, x2, y1, y2 = _controls(left, right, span / duration)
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

    def _segment(
        self, times: Tuple[float, ...], value: float, *, incoming: bool = False
    ) -> Tuple[TimeKeyframe, TimeKeyframe]:
        """Select the requested side of a key, using the only available side at endpoints."""
        if not _finite(value) or not times[0] <= value <= times[-1]:
            raise ValueError("Sample time must be inside the segment.")
        index = (bisect_left if incoming else bisect_right)(times, value) - 1
        index = max(0, min(index, len(times) - 2))
        return self.keyframes[index], self.keyframes[index + 1]

    def source_at(self, at: float) -> float:
        """Return source seconds at a clip-local time."""
        left, right = self._segment(tuple(k.at for k in self.keyframes), at)
        return source_at(left, right, at)

    def speed_at(self, at: float, side: Literal["incoming", "outgoing"] = "outgoing") -> float:
        """Return source seconds per playback second at a clip-local time.

        :param side: Limit at a split key. Endpoints use the only available side.
        """
        if side not in ("incoming", "outgoing"):
            raise ValueError("Speed side must be incoming or outgoing.")
        left, right = self._segment(tuple(k.at for k in self.keyframes), at, incoming=side == "incoming")
        duration = right.at - left.at
        speed = (right.source - left.source) / duration
        if at == left.at:
            return left.outgoing.speed if left.outgoing else speed
        if at == right.at:
            return right.incoming.speed if right.incoming else speed
        if left.outgoing is None and right.incoming is None:
            return speed
        x1, x2, y1, y2 = _controls(left, right, speed)
        u = _solve_bezier(x1, x2, (at - left.at) / duration)
        return speed * (_bezier_derivative(y1, y2, u) / _bezier_derivative(x1, x2, u))

    def timeline_at(self, source: float) -> float:
        """Return clip-local playback seconds for a source time in seconds."""
        left, right = self._segment(tuple(k.source for k in self.keyframes), source)
        if source == left.source:
            return left.at
        if source == right.source:
            return right.at
        duration = right.at - left.at
        span = right.source - left.source
        position = (source - left.source) / span
        if left.outgoing is not None or right.incoming is not None:
            x1, x2, y1, y2 = _controls(left, right, span / duration)
            u = _solve_bezier(y1, y2, position)
            position = _bezier(0, x1, 1 - x2, 1, u)
        return left.at + position * duration

    def sample_frames(self, frame_count: int) -> Tuple[float, ...]:
        """Return source seconds for an exact output frame budget.

        Sample the clip-local interval including its start and excluding its end.
        :raises ValueError: If the frame count is not a positive integer.
        """
        if type(frame_count) is not int or frame_count <= 0:
            raise ValueError("Frame count must be a positive integer.")

        start = self.keyframes[0].at
        end = self.keyframes[-1].at
        duration = end - start
        return tuple(self.source_at(start + duration * (i / frame_count)) for i in range(frame_count))

    def smoothed(self) -> "TimeMap":
        """Smooth interior keyframes without replacing manual handles.

        :raises ValueError: If smoothing would stop or reverse playback.
        """
        keys = list(self.keyframes)
        rates = [(b.source - a.source) / (b.at - a.at) for a, b in zip(keys, keys[1:])]

        for i, (a, b) in enumerate(zip(rates, rates[1:]), 1):
            key = keys[i]
            if key.incoming is not None or key.outgoing is not None:
                continue

            low, high = sorted((a, b))
            speed = low * (2 / (1 + low / high))
            handle = TimeHandle(speed)
            keys[i] = replace(key, incoming=handle, outgoing=handle)

        return TimeMap(tuple(keys))
