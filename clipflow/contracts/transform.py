"""Sample portable two-dimensional transforms on a square-pixel canvas."""

from dataclasses import dataclass
from math import cos, isfinite, radians, sin
from typing import Tuple, Union

from pydantic import BaseModel, ConfigDict, StrictFloat, field_validator

from clipflow.contracts.scalar_curve import ScalarCurve

Parameter = Union[StrictFloat, ScalarCurve]


@dataclass(frozen=True)
class TransformSample:
    """Store the transform at one instant in canvas pixels, scale ratio and degrees."""

    anchor_x_px: float
    anchor_y_px: float
    offset_x_px: float
    offset_y_px: float
    scale: float
    rotation_deg: float

    def map_point(self, x_px: float, y_px: float) -> Tuple[float, float]:
        """Scale and rotate a canvas point around the anchor, then translate it."""
        dx = (x_px - self.anchor_x_px) * self.scale
        dy = (y_px - self.anchor_y_px) * self.scale
        angle = radians(self.rotation_deg)
        c, s = cos(angle), sin(angle)
        return (
            self.anchor_x_px + self.offset_x_px + c * dx - s * dy,
            self.anchor_y_px + self.offset_y_px + s * dx + c * dy,
        )


class Transform2D(BaseModel):
    """Animate a layer already fitted to a canvas with its origin at the top left.

    Anchor and offset use fractions of width and height, positive right and down.
    Scale is a uniform ratio. Positive rotation is clockwise in degrees.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    anchor_x: Parameter = 0.5
    anchor_y: Parameter = 0.5
    offset_x: Parameter = 0.0
    offset_y: Parameter = 0.0
    scale: Parameter = 1.0
    rotation_deg: Parameter = 0.0

    @field_validator("scale")
    @classmethod
    def positive_scale(cls, value: Parameter) -> Parameter:
        """Reject nonpositive scale at any key while allowing Bézier overshoot."""
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        if any(v <= 0 for v in values):
            raise ValueError("Scale must be positive.")
        return value

    def sample(self, progress: float, *, width: int, height: int) -> TransformSample:
        """Evaluate all parameters at normalized effect progress in [0, 1].

        :raises ValueError: For invalid dimensions, progress or sampled values.
        """
        if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
            raise ValueError("Canvas dimensions must be positive integers.")
        if type(progress) not in (int, float) or not 0 <= progress <= 1:
            raise ValueError("Progress must be a finite number from 0 to 1.")

        def resolve(parameter: Parameter, unit: int = 1) -> float:
            value = parameter.value_at(progress) if isinstance(parameter, ScalarCurve) else parameter
            result = value * unit
            if not isfinite(result):
                raise ValueError("Transform values must be finite.")
            return result

        scale = resolve(self.scale)
        if scale <= 0:
            raise ValueError("Sampled scale must be positive.")
        return TransformSample(
            anchor_x_px=resolve(self.anchor_x, width),
            anchor_y_px=resolve(self.anchor_y, height),
            offset_x_px=resolve(self.offset_x, width),
            offset_y_px=resolve(self.offset_y, height),
            scale=scale,
            rotation_deg=resolve(self.rotation_deg),
        )
