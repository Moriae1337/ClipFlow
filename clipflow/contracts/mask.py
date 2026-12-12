"""Describe an animated geometric mask in layer or canvas coordinates."""

from dataclasses import dataclass
from math import cos, hypot, isfinite, radians, sin
from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool, field_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, nonnegative_keys, resolve

Shape = Literal["ellipse", "rectangle", "linear"]


@dataclass(frozen=True)
class MaskSample:
    """Resolve the coverage of a rotated shape with a soft boundary in pixels."""

    shape: Shape
    x_px: float
    y_px: float
    width_px: float
    height_px: float
    angle_deg: float
    feather_px: float
    invert: bool

    def coverage(self, x_px: float, y_px: float) -> float:
        """Return an alpha multiplier at a pixel center.

        The linear mask covers local x ≤ 0. Ellipse feather uses the smaller radius.
        Zero-area closed shapes are empty before inversion.
        """
        if not isfinite(x_px) or not isfinite(y_px):
            raise ValueError("Mask coordinates must be finite.")
        dx, dy = x_px - self.x_px, y_px - self.y_px
        # Exact quarter turns keep every point on a hard edge on the same side.
        angle = self.angle_deg % 360
        if angle % 90 == 0:
            c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(angle // 90)]
        else:
            c, s = cos(radians(angle)), sin(radians(angle))
        x = c * dx + s * dy
        y = -s * dx + c * dy
        a, b = self.width_px / 2, self.height_px / 2
        if self.shape == "linear":
            distance = -x
        elif not a or not b:
            return float(self.invert)
        elif self.shape == "ellipse":
            distance = (1 - hypot(x / a, y / b)) * min(a, b)
        else:
            distance = min(a - abs(x), b - abs(y))
        if self.feather_px:
            t = min(1.0, max(0.0, 0.5 + distance / self.feather_px))
            alpha = t * t * (3 - 2 * t)
        else:
            alpha = float(distance >= 0)
        return 1 - alpha if self.invert else alpha


class Mask(BaseModel):
    """Multiply coverage with an animated ellipse, rectangle or half-plane.

    Center and size use fractions of the corresponding canvas axes. Positive angles
    turn clockwise. Feather spans a fraction of the shorter side across the boundary.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    shape: Shape
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    width: Animated = 1.0
    height: Animated = 1.0
    angle_deg: Animated = 0.0
    feather: Animated = 0.0
    invert: StrictBool = False

    _lengths = field_validator("width", "height", "feather")(nonnegative_keys)

    def sample(self, progress: float, *, width: int, height: int) -> MaskSample:
        """Resolve the mask on the same pixel grid as the layer being processed."""
        check_canvas(width, height)
        w = resolve(self.width, progress, width)
        h = resolve(self.height, progress, height)
        feather = resolve(self.feather, progress, min(width, height))
        if min(w, h, feather) < 0:
            raise ValueError("Sampled mask lengths must be nonnegative.")
        return MaskSample(
            self.shape,
            resolve(self.center_x, progress, width),
            resolve(self.center_y, progress, height),
            w,
            h,
            resolve(self.angle_deg, progress),
            feather,
            self.invert,
        )
