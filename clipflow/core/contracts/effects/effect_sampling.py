"""Shared numeric rules for normalized visual effects."""

from dataclasses import dataclass
from hashlib import sha256
from math import floor, isfinite
from typing import Any, ClassVar, Mapping, Tuple, Union

from pydantic import BaseModel, ConfigDict, StrictFloat, ValidationInfo, field_validator

from clipflow.core.contracts.scalar_curve import ScalarCurve, key_values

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


def within(name: str, value: float, low: float, high: float) -> float:
    """Return a finite value clamped to its bounds.

    Raises:
        ValueError: If the value leaves the bounds by more than rounding error.
    """
    if not isfinite(value) or not low - 1e-12 <= value <= high + 1e-12:
        raise ValueError(f"{name} must stay within [{low}, {high}], received {value}.")
    return float(min(high, max(low, value)))


@dataclass(frozen=True)
class Control:
    """Store scalar bounds in editorial units, independent of adapters."""

    default: float
    low: float
    high: float
    unit: str = "fraction"


strength = Control(1, 0, 1)
center = Control(0.5, 0, 1)


def check(name: str, value: float, spec: Control) -> float:
    """Clamp a value to a control's bounds, rejecting it past rounding error."""
    return within(name, value, spec.low, spec.high)


def bounds(controls: dict[str, Control]) -> dict[str, tuple[float, float]]:
    """Give the lowest and highest value of each control."""
    return {name: (spec.low, spec.high) for name, spec in controls.items()}


class Bounded(BaseModel):
    """A model whose animated fields stay inside fixed bounds, at every key and at every sampled frame.

    Attributes:
        limits: Lowest and highest value for each bounded field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    limits: ClassVar[Mapping[str, Tuple[float, float]]] = {}

    @field_validator("*")
    @classmethod
    def check_limits(cls, value: Any, info: ValidationInfo) -> Any:
        name = str(info.field_name)
        if value is not None and name in cls.limits:
            for number in key_values(value):
                within(name, number, *cls.limits[name])
        return value

    def at(self, name: str, progress: float) -> float:
        """Sample a bounded field, rejecting Bézier excursions between valid keys."""
        return within(name, resolve(getattr(self, name), progress), *self.limits[name])
