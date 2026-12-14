"""Describe conversion between rectangular strips and polar disks."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, resolve
from clipflow.contracts.scalar_curve import ScalarCurve

PolarMode = Literal["wrap", "unwrap"]
PolarEdge = Literal["transparent", "mirror", "repeat"]
_LIMITS = {
    "amount": (0, 1),
    "radius": (0.005, 8),
    "rotation_deg": (-36000, 36000),
    "center_x": (0, 1),
    "center_y": (0, 1),
}


def _checked(name: str, value: float) -> float:
    lo, hi = _LIMITS[name]
    if not lo - 1e-12 <= value <= hi + 1e-12:
        raise ValueError(f"Polar {name} must stay within [{lo}, {hi}].")
    return min(hi, max(lo, value))


@dataclass(frozen=True)
class PolarSample:
    """Store pixel-center coordinates and clockwise rotation in turns."""

    mode: PolarMode
    amount: float
    radius_px: float
    rotation: float
    x_px: float
    y_px: float
    edge: PolarEdge


class PolarCoordinatesEffect(BaseModel):
    """Wrap columns clockwise from the top or unwrap a disk into a strip."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["polar_coordinates"] = "polar_coordinates"
    mode: PolarMode = "wrap"
    amount: Animated = 1.0
    radius: Animated = 0.5
    rotation_deg: Animated = 0.0
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    edge: PolarEdge = "transparent"

    @field_validator(*_LIMITS)
    @classmethod
    def validate_controls(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (k.value for k in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for v in values:
            _checked(info.field_name, v)
        return value

    def sample(self, progress: float, *, width: int, height: int) -> PolarSample:
        """Resolve curves and scale radius by the short side."""
        check_canvas(width, height)

        def control(name: str) -> float:
            return _checked(name, resolve(getattr(self, name), progress))

        return PolarSample(
            self.mode,
            control("amount"),
            control("radius") * min(width, height),
            (control("rotation_deg") % 360) / 360,
            control("center_x") * width - 0.5,
            control("center_y") * height - 0.5,
            self.edge,
        )
