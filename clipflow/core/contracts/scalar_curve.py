"""Evaluate one animated parameter independently of the rendering engine."""

from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator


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

    def value_at(self, progress: float) -> float:
        """Evaluate normalized progress in [0, 1], preserving exact key values.

        A missing handle sits one third along the straight line to the adjacent key.
        """
        if type(progress) not in (int, float) or not 0 <= progress <= 1:
            raise ValueError("Progress must be a finite number from 0 to 1.")

        keys = self.keys
        if progress == 1:
            return keys[-1].value
        # Find the half-open segment without allocating a time array on every frame.
        lo, hi = 0, len(keys) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if progress < keys[mid].at:
                hi = mid
            else:
                lo = mid
        left, right = keys[lo], keys[hi]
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
    for key in value.keys if isinstance(value, ScalarCurve) else ():
        if any(point is not None and not low <= point.value <= high for point in (key, key.incoming, key.outgoing)):
            raise ValueError(f"{name} keys and handles must be within [{low}, {high}].")
    return value


def key_values(value) -> tuple:
    """Return every number an animated value holds: its curve keys, or the constant itself."""
    return tuple(key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
