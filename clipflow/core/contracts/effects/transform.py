"""Sample transforms, motion tiles and camera shake on a square-pixel canvas."""

from dataclasses import dataclass
from math import cos, isfinite, radians, sin, tau
from typing import Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, field_validator

from clipflow.core.contracts.effects.effect_sampling import (
    Animated,
    check_canvas,
    noise_channels,
    nonnegative_keys,
    resolve,
)
from clipflow.core.contracts.scalar_curve import ScalarCurve, key_values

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
        values = key_values(value)
        if any(v <= 0 for v in values):
            raise ValueError("Scale must be positive.")
        return value

    def sample(self, progress: float, *, width: int, height: int) -> TransformSample:
        """Evaluate all parameters at normalized effect progress in [0, 1].

        Raises:
            ValueError: For invalid dimensions, progress or sampled values.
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


class TransformEffect(Transform2D):
    kind: Literal["transform"] = "transform"


TileMode = Literal["mirror", "repeat", "transparent"]


@dataclass(frozen=True)
class MotionTileSample:
    """Transform a canvas-sized tile with an explicit edge policy."""

    transform: TransformSample
    mode: TileMode


class MotionTileEffect(BaseModel):
    """Move the input tile across a fixed canvas, mirroring, repeating or leaving clear edges."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["motion_tile"] = "motion_tile"
    mode: TileMode = "mirror"
    transform: Transform2D = Transform2D()

    def sample(self, progress: float, *, width: int, height: int) -> MotionTileSample:
        """Resolve the tile transform at a shutter sample."""
        return MotionTileSample(self.transform.sample(progress, width=width, height=height), self.mode)


class CameraShakeEffect(BaseModel):
    """Start a directional oscillation at peak offset on the effect clock.

    Amplitude is a fraction of the shorter side. Direction is clockwise from +x.
    Cycles span the full window. Decay scales motion by (1 - progress) ** decay.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["camera_shake"] = "camera_shake"
    amplitude: Animated = 0.02
    direction_deg: Animated = 0.0
    rotation_deg: Animated = 0.0
    cycles: float = Field(default=3.0, strict=True, gt=0)
    cross_ratio: float = Field(default=0.0, strict=True, ge=0, le=1)
    decay: float = Field(default=2.0, strict=True, ge=0)
    mode: TileMode = "mirror"

    seed: Optional[int] = Field(default=None, ge=0, le=4294967295, strict=True, exclude_if=lambda v: v is None)

    _length = field_validator("amplitude")(nonnegative_keys)

    def sample(self, progress: float, *, width: int, height: int) -> MotionTileSample:
        """Return the mirrorable pose at one frame or fractional shutter position."""
        check_canvas(width, height)
        amplitude = resolve(self.amplitude, progress, min(width, height))
        if amplitude < 0:
            raise ValueError("Sampled amplitude must be nonnegative.")
        angle = radians(resolve(self.direction_deg, progress) % 360)
        gain = (1 - progress) ** self.decay if self.decay else 1.0
        if self.seed is None:
            phase = tau * ((self.cycles * progress) % 1)
            x, y, roll = cos(phase), sin(phase), cos(phase)
        else:
            x, y, roll = noise_channels(self.seed, self.cycles * progress)
        along = gain * x
        across = gain * self.cross_ratio * y
        pose = TransformSample(
            anchor_x_px=width / 2,
            anchor_y_px=height / 2,
            offset_x_px=amplitude * (along * cos(angle) - across * sin(angle)),
            offset_y_px=amplitude * (along * sin(angle) + across * cos(angle)),
            scale=1.0,
            rotation_deg=resolve(self.rotation_deg, progress) * (gain * roll),
        )
        return MotionTileSample(pose, self.mode)
