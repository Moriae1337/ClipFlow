"""Shared numeric rules for normalized visual effects."""

from hashlib import sha256
from math import floor, isfinite
from typing import Tuple, Union

from pydantic import StrictFloat

from clipflow.contracts.scalar_curve import ScalarCurve

Animated = Union[StrictFloat, ScalarCurve]


def check_canvas(width: int, height: int) -> None:
    """Require positive square-pixel canvas dimensions."""
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("Canvas dimensions must be positive integers.")


def check_progress(progress: float) -> None:
    """Validate normalized progress even for an empty stack."""
    if type(progress) not in (float, int) or not 0 <= progress <= 1:
        raise ValueError("Progress must be a finite number from 0 to 1.")


def resolve(parameter: Animated, progress: float, unit: int = 1) -> float:
    """Sample an effect parameter, optionally converting fractions to pixels."""
    check_progress(progress)
    value = parameter.value_at(progress) if isinstance(parameter, ScalarCurve) else parameter
    value *= unit
    if not isfinite(value):
        raise ValueError("Sampled parameter must be finite.")
    return value


def noise_channels(seed: int, position: float) -> Tuple[float, float, float]:
    """Interpolate three stateless signed channels between integer knots."""
    index = floor(position)
    t = position - index
    weight = t * t * (3 - 2 * t)
    a, b = (sha256(f"{seed}:{i}".encode("ascii")).digest() for i in (index, index + 1))

    def channel(start: int) -> float:
        x = int.from_bytes(a[start:start + 4], "big")
        y = int.from_bytes(b[start:start + 4], "big")
        return (x + weight * (y - x)) * (2 / 4294967295) - 1

    return channel(0), channel(4), channel(8)


def nonnegative_keys(parameter: Animated) -> Animated:
    """Check constant or keyed lengths before evaluating intermediate values."""
    values = (key.value for key in parameter.keys) if isinstance(parameter, ScalarCurve) else (parameter,)
    if any(v < 0 for v in values):
        raise ValueError("Lengths must be nonnegative.")
    return parameter
