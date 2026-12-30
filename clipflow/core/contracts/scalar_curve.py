"""Evaluate one animated parameter independently of the rendering engine."""

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from operator import attrgetter
from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

_KEY_TIME = attrgetter("at")


def check_progress(progress: float) -> None:
    """Validate normalized progress for curves and effect stacks."""
    if type(progress) not in (float, int) or not 0 <= progress <= 1:
        raise ValueError("Progress must be a finite number from 0 to 1.")


def segment_index(keys: Sequence, at: float) -> int:
    """Find the segment starting at or before `at` among validated keys, including the final endpoint."""
    return bisect_right(keys, at, 1, len(keys) - 1, key=_KEY_TIME) - 1


def cubic_bezier(p0: float, p1: float, p2: float, p3: float, u: float) -> float:
    """Evaluate a cubic Bézier coordinate."""
    v = 1.0 - u
    return v**3 * p0 + 3 * v**2 * u * p1 + 3 * v * u**2 * p2 + u**3 * p3


def solve_normalized(a: float, b: float, position: float) -> float:
    """Find u for an increasing cubic with controls (0, a, 1 - b, 1).

    Args:
        position: Normalized coordinate in [0, 1].

    Returns:
        Approximate parameter. Callers handle exact endpoint values.
    """
    lo, hi = 0.0, 1.0
    for _ in range(53):
        u = (lo + hi) / 2
        value = cubic_bezier(0, a, 1 - b, 1, u)
        if value == position:
            return u
        if value < position:
            lo = u
        else:
            hi = u
    return u


class ScalarHandle(BaseModel):
    """Place a Bézier control point relative to its key in time.

    :ivar value: Absolute control value in the animated parameter's units.
    :ivar influence: Reach toward the adjacent key as a percentage of the segment.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    value: float = Field(strict=True)
    influence: float = Field(default=100 / 3, strict=True, ge=0, le=100)


class ScalarKey(BaseModel):
    """Set a parameter value at normalized effect progress."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    at: float = Field(strict=True, ge=0, le=1)
    value: float = Field(strict=True)
    incoming: Optional[ScalarHandle] = None
    outgoing: Optional[ScalarHandle] = None
    hold: StrictBool = Field(default=False, description="Keep this value up to the next key, then switch.")


class ScalarCurve(BaseModel):
    """Animate one scalar across the full effect, with linear segments by default."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    keys: Tuple[ScalarKey, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_keys(self) -> "ScalarCurve":
        """Require ordered keys and handles that belong to a segment."""
        if self.keys[0].at != 0 or self.keys[-1].at != 1:
            raise ValueError("Keys must start at 0 and end at 1.")
        if any(a.at >= b.at for a, b in zip(self.keys, self.keys[1:])):
            raise ValueError("Key positions must increase strictly.")
        if self.keys[0].incoming is not None or self.keys[-1].outgoing is not None:
            raise ValueError("Handles must point into the effect.")
        if self.keys[-1].hold:
            raise ValueError("A hold needs a following key.")
        for left, right in zip(self.keys, self.keys[1:]):
            if left.hold and (left.outgoing or right.incoming):
                raise ValueError("A hold cannot also have Bézier handles on the same segment.")
        return self

    def control_values(self) -> Iterator[float]:
        """Yield each key value followed by its incoming and outgoing handle values, if present."""
        for key in self.keys:
            yield key.value
            if key.incoming is not None:
                yield key.incoming.value
            if key.outgoing is not None:
                yield key.outgoing.value

    def value_at(self, progress: float) -> float:
        """Evaluate normalized progress in [0, 1], preserving exact key values.

        A missing handle sits one third along the straight line to the adjacent key.
        """
        check_progress(progress)

        keys = self.keys
        if progress == 1:
            return keys[-1].value
        index = segment_index(keys, progress)
        left, right = keys[index], keys[index + 1]
        if progress == left.at or left.hold:
            return left.value
        t = (progress - left.at) / (right.at - left.at)
        a, b = left.outgoing, right.incoming
        start, end = left.value, right.value
        if a is None and b is None:
            return (1 - t) * start + t * end
        u = solve_normalized(a.influence / 100 if a else 1 / 3, b.influence / 100 if b else 1 / 3, t)
        p1 = a.value if a else (2 / 3) * start + end / 3
        p2 = b.value if b else start / 3 + (2 / 3) * end
        return cubic_bezier(start, p1, p2, end, u)


def keep_within(name: str, value, low: float, high: float):
    """Return an animated value whose keys and handles all lie in [low, high]. Constants pass unchecked.

    Bounding the handles too keeps every point between the keys inside the range.
    """
    if isinstance(value, ScalarCurve) and any(not low <= v <= high for v in value.control_values()):
        raise ValueError(f"{name} keys and handles must be within [{low}, {high}].")
    return value


def key_values(value) -> tuple:
    """Return every number an animated value holds: its curve keys, or the constant itself."""
    return tuple(key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
