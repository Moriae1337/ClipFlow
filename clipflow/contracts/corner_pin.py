"""Describe four animated destinations in normalized canvas coordinates."""

from dataclasses import dataclass
from typing import Literal, Tuple

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, resolve
from clipflow.contracts.scalar_curve import ScalarCurve

Point = Tuple[float, float]
Quad = Tuple[Point, Point, Point, Point]


def _bounded(value: float) -> float:
    if not -4 - 1e-12 <= value <= 5 + 1e-12:
        raise ValueError("Corner coordinates must stay within [-4, 5].")
    return min(5.0, max(-4.0, value))


class PinPoint(BaseModel):
    """Locate a canvas point with independently animated axes."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    x: Animated
    y: Animated

    @field_validator("x", "y")
    @classmethod
    def check_keys(cls, value: Animated) -> Animated:
        if isinstance(value, ScalarCurve):
            for key in value.keys:
                _bounded(key.value)
        else:
            _bounded(value)
        return value

    def sample(self, progress: float) -> Point:
        """Validate the interpolated point including BÃ©zier overshoot."""
        return _bounded(resolve(self.x, progress)), _bounded(resolve(self.y, progress))


@dataclass(frozen=True)
class CornerPinSample:
    """Store pixel-edge destinations clockwise from top left."""

    corners: Quad


class CornerPinEffect(BaseModel):
    """Map the entire layer onto a convex clockwise quadrilateral."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["corner_pin"] = "corner_pin"
    top_left: PinPoint = PinPoint(x=0, y=0)
    top_right: PinPoint = PinPoint(x=1, y=0)
    bottom_right: PinPoint = PinPoint(x=1, y=1)
    bottom_left: PinPoint = PinPoint(x=0, y=1)

    def _quad(self, progress: float) -> Quad:
        points = (
            self.top_left.sample(progress),
            self.top_right.sample(progress),
            self.bottom_right.sample(progress),
            self.bottom_left.sample(progress),
        )
        for i, (x, y) in enumerate(points):
            ax, ay = points[i - 1]
            bx, by = points[(i + 1) % 4]
            if (x - ax) * (by - y) - (y - ay) * (bx - x) <= 1e-6:
                raise ValueError("Corner pin requires a convex clockwise quad without collapsed edges.")
        return points

    @model_validator(mode="after")
    def validate_endpoints(self) -> "CornerPinEffect":
        self._quad(0.0)
        self._quad(1.0)
        return self

    def sample(self, progress: float, *, width: int, height: int) -> CornerPinSample:
        """Convert normalized edges into pixel-center coordinates at this frame."""
        check_canvas(width, height)
        pts = self._quad(progress)
        return CornerPinSample(tuple((x * width - 0.5, y * height - 0.5) for x, y in pts))
