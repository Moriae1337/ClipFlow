"""Blurs, sharpening and color channel separation on a canvas."""

from dataclasses import dataclass
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from clipflow.core.contracts.effects.effect_sampling import (
    Animated,
    Bounded,
    check_canvas,
    nonnegative_keys,
    resolve,
)
from clipflow.core.contracts.effects.fractal_noise import FractalNoise, NoiseSample
from clipflow.core.contracts.mask import Mask, MaskSample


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
            self.at("center_x", progress) * width - 0.5,
            self.at("center_y", progress) * height - 0.5,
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


@dataclass(frozen=True)
class SpinBlurSample:
    """Keep the full arc in degrees and the pivot in canvas fractions."""

    angle_deg: float
    center_x: float
    center_y: float


class SpinBlurEffect(Bounded):
    """Blur along a symmetric arc without changing the layer's orientation."""

    kind: Literal["spin_blur"] = "spin_blur"
    angle_deg: Animated = 8.0
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    limits = {"angle_deg": (0, 360), "center_x": (0, 1), "center_y": (0, 1)}

    def sample(self, progress: float, *, width: int, height: int) -> SpinBlurSample:
        """Reject excursions outside the arc or canvas after sampling Bézier curves."""
        check_canvas(width, height)
        return SpinBlurSample(
            self.at("angle_deg", progress),
            self.at("center_x", progress),
            self.at("center_y", progress),
        )


@dataclass(frozen=True)
class SharpenSample:
    """Store Gaussian radius in short-side fractions and detail gain."""

    radius: float
    amount: float


class SharpenEffect(Bounded):
    """Increase local contrast while retaining layer coverage."""

    kind: Literal["sharpen"] = "sharpen"
    radius: Animated = 0.002
    amount: Animated = 0.5
    limits = {"radius": (0.0001, 0.05), "amount": (0, 4)}

    def sample(self, progress: float, *, width: int, height: int) -> SharpenSample:
        """Validate interpolated values including Bézier excursions."""
        check_canvas(width, height)
        return SharpenSample(
            self.at("radius", progress),
            self.at("amount", progress),
        )


@dataclass(frozen=True)
class CameraLensBlurSample:
    """Describe the outer aperture radius in pixels and clockwise vertex rotation."""

    radius_px: float
    blades: int
    rotation_deg: float


class CameraLensBlurEffect(Bounded):
    """Defocus the whole layer through a circular or regular polygonal aperture."""

    kind: Literal["camera_lens_blur"] = "camera_lens_blur"
    radius: Animated = 0.01
    blades: int = Field(default=0, strict=True, ge=0, le=12)
    rotation_deg: Animated = 0.0
    limits = {"radius": (0, 0.05)}

    @field_validator("blades")
    @classmethod
    def validate_blades(cls, value: int) -> int:
        if value in (1, 2):
            raise ValueError("Use 0 for a disk or 3 to 12 blades.")
        return value

    def sample(self, progress: float, *, width: int, height: int) -> CameraLensBlurSample:
        """Evaluate aperture curves in the output canvas frame."""
        check_canvas(width, height)
        radius = self.at("radius", progress) * min(width, height)
        return CameraLensBlurSample(radius, self.blades, resolve(self.rotation_deg, progress))


@dataclass(frozen=True)
class CompoundBlurSample:
    """Store the maximum Gaussian sigma in pixels and the evaluated map source."""

    max_sigma_px: float
    blur_map: Union[MaskSample, NoiseSample, Literal["luma", "inverted_luma"]]


class CompoundBlurEffect(Bounded):
    """Use layer luma or a geometric mask to vary blur without cutting out the layer."""

    kind: Literal["compound_blur"] = "compound_blur"
    max_sigma: Animated = 0.01
    blur_map: Union[Mask, FractalNoise, Literal["luma", "inverted_luma"]] = "luma"
    limits = {"max_sigma": (0, 0.05)}

    def sample(self, progress: float, *, width: int, height: int) -> CompoundBlurSample:
        """Evaluate the strength and any mask curves at the same frame."""
        check_canvas(width, height)
        sigma = self.at("max_sigma", progress) * min(width, height)
        source = self.blur_map
        if isinstance(source, (Mask, FractalNoise)):
            return CompoundBlurSample(sigma, source.sample(progress, width=width, height=height))
        return CompoundBlurSample(sigma, source)


@dataclass(frozen=True)
class BoxBlurSample:
    """Store the two pixel radii per pass and repetition count."""

    radius_x_px: float
    radius_y_px: float
    passes: int


class BoxBlurEffect(Bounded):
    """Average a rectangle, linking the vertical radius to the horizontal curve by default."""

    kind: Literal["box_blur"] = "box_blur"
    radius_x: Animated = 0.01
    radius_y: Optional[Animated] = None
    passes: int = Field(default=1, strict=True, ge=1, le=5)
    limits = {"radius_x": (0, 0.1), "radius_y": (0, 0.1)}

    def sample(self, progress: float, *, width: int, height: int) -> BoxBlurSample:
        """Evaluate both axes in short-side units, retaining subpixel radii."""
        check_canvas(width, height)
        side = min(width, height)
        x = self.at("radius_x", progress) * side
        y = x if self.radius_y is None else self.at("radius_y", progress) * side
        return BoxBlurSample(x, y, self.passes)
