"""Shared numeric rules for normalized visual effects."""

from math import isfinite
from typing import Union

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


def nonnegative_keys(parameter: Animated) -> Animated:
    """Check constant or keyed lengths before evaluating intermediate values."""
    values = (key.value for key in parameter.keys) if isinstance(parameter, ScalarCurve) else (parameter,)
    if any(v < 0 for v in values):
        raise ValueError("Lengths must be nonnegative.")
    return parameter
