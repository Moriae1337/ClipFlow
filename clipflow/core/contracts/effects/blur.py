"""Blurs and color channel separation on a canvas."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from clipflow.core.contracts.effects.effect_sampling import (
    Animated,
    Bounded,
    check_canvas,
    nonnegative_keys,
    pixel_center,
    resolve,
)


@dataclass(frozen=True)
class BlurSample:
    """Give Gaussian standard deviations in pixels along two perpendicular axes."""

    sigma_px: float
    perpendicular_px: float
    angle_deg: float


class Blur(BaseModel):
    """Blur premultiplied color and alpha together.

    Sigma is a fraction of the shorter canvas side. The perpendicular ratio
    ranges from directional (0) to circular (1). Degrees rotate clockwise from +x.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    sigma: Animated = 0.0
    perpendicular_ratio: float = Field(default=1.0, strict=True, ge=0, le=1)
    angle_deg: Animated = 0.0

    _length = field_validator("sigma")(nonnegative_keys)

    def sample(self, progress: float, *, width: int, height: int) -> BlurSample:
        """Evaluate at normalized progress, rejecting negative Bézier excursions."""
        check_canvas(width, height)
        sigma = resolve(self.sigma, progress, min(width, height))
        if sigma < 0:
            raise ValueError("Sampled sigma must be nonnegative.")
        return BlurSample(sigma, sigma * self.perpendicular_ratio, resolve(self.angle_deg, progress))


@dataclass(frozen=True)
class AberrationSample:
    """Color fringe settings on one frame; the center is in pixels."""

    amount: float
    x_px: float
    y_px: float


class ChromaticAberrationEffect(Bounded):
    """Offset red and blue sampling positions by opposite fractions of the radius."""

    kind: Literal["chromatic_aberration"] = "chromatic_aberration"
    amount: Animated = 0.01
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    limits = {"amount": (-0.25, 0.25), "center_x": (0, 1), "center_y": (0, 1)}

    def sample(self, progress: float, *, width: int, height: int) -> AberrationSample:
        """Convert the normalized center to pixel coordinates and check curve excursions."""
        check_canvas(width, height)
        return AberrationSample(
            self.at("amount", progress),
            *pixel_center(self, progress, width, height),
        )


class BlurEffect(Blur):
    kind: Literal["blur"] = "blur"


@dataclass(frozen=True)
class DirectionalBlurSample:
    """Keep line length in short-side fractions and clockwise angle in degrees."""

    length: float
    angle_deg: float


class DirectionalBlurEffect(Bounded):
    """Average a line of samples across premultiplied color and alpha."""

    kind: Literal["directional_blur"] = "directional_blur"
    length: Animated = 0.04
    angle_deg: Animated = 0.0
    limits = {"length": (0, 0.5), "angle_deg": (-3600, 3600)}

    def sample(self, progress: float, *, width: int, height: int) -> DirectionalBlurSample:
        """Reject out-of-range Bézier excursions at the sampled progress."""
        check_canvas(width, height)
        return DirectionalBlurSample(
            self.at("length", progress),
            self.at("angle_deg", progress),
        )


@dataclass(frozen=True)
class ZoomBlurSample:
    """Store radial scale change and normalized center coordinates."""

    amount: float
    center_x: float
    center_y: float


class ZoomBlurEffect(Bounded):
    """Average outward zooms around an animated point on the canvas."""

    kind: Literal["zoom_blur"] = "zoom_blur"
    amount: Animated = 0.08
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    limits = {"amount": (0, 0.75), "center_x": (0, 1), "center_y": (0, 1)}

    def sample(self, progress: float, *, width: int, height: int) -> ZoomBlurSample:
        """Check sampled values as Bézier handles may overshoot valid keys."""
        check_canvas(width, height)
        return ZoomBlurSample(
            self.at("amount", progress),
            self.at("center_x", progress),
            self.at("center_y", progress),
        )
