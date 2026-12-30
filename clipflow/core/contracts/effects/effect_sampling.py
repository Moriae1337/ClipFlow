"""Shared numeric rules for normalized visual effects."""

from dataclasses import dataclass
from hashlib import sha256
from math import cos, floor, isfinite, radians, sin
from typing import Annotated, Any, ClassVar, Mapping, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, ValidationInfo, field_validator

from clipflow.core.contracts.scalar_curve import ScalarCurve, check_progress, key_values

Animated = Union[StrictFloat, ScalarCurve]
Color = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]


def check_canvas(width: int, height: int) -> None:
    """Require positive square-pixel canvas dimensions."""
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("Canvas dimensions must be positive integers.")


def sample_scalar(parameter: Animated, progress: float) -> float:
    """Validate progress once for both curves and constants."""
    if isinstance(parameter, ScalarCurve):
        return parameter.value_at(progress)
    check_progress(progress)
    return parameter


def resolve(parameter: Animated, progress: float, unit: int = 1) -> float:
    """Sample an effect parameter, optionally converting fractions to pixels."""
    value = sample_scalar(parameter, progress) * unit
    if not isfinite(value):
        raise ValueError("Sampled parameter must be finite.")
    return value


def unit_direction(degrees: float) -> tuple[float, float]:
    """Return a unit vector with rounding that keeps axis-aligned directions exact."""
    angle = radians(degrees % 360)
    return round(cos(angle), 15), round(sin(angle), 15)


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
    if any(v < 0 for v in key_values(parameter)):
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


def check_controls(label: str, specs: dict[str, Control], mix: Animated, params: dict[str, Animated]) -> None:
    """Check the mix and each known parameter at every key before sampling."""
    for name, value in [("mix", mix), *params.items()]:
        spec = strength if name == "mix" else specs[name]
        for number in key_values(value):
            check(f"{label}.{name}", number, spec)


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


def pixel_center(effect: Bounded, progress: float, width: int, height: int) -> tuple[float, float]:
    """Map a normalized pivot to raster coordinates with pixel centers at integer indices."""
    return effect.at("center_x", progress) * width - 0.5, effect.at("center_y", progress) * height - 0.5
