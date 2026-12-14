"""Sample ordered layer operations without depending on a rendering engine."""

from dataclasses import dataclass
from math import cos, radians, sin, tau
from typing import Annotated, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from clipflow.contracts.bezier_warp import BezierWarpEffect, BezierWarpSample
from clipflow.contracts.blur import Blur, BlurSample
from clipflow.contracts.chromatic_aberration import AberrationSample, ChromaticAberrationEffect
from clipflow.contracts.compositing import BlendMode, Strength
from clipflow.contracts.corner_pin import CornerPinEffect, CornerPinSample
from clipflow.contracts.effect_sampling import (
    Animated,
    check_canvas,
    check_progress,
    noise_channels,
    nonnegative_keys,
    resolve,
)
from clipflow.contracts.fractal_noise import FractalNoise, NoiseSample
from clipflow.contracts.generators import (
    CheckerboardEffect,
    FourColorGradientEffect,
    GeneratorSample,
    GradientRampEffect,
    GridEffect,
)
from clipflow.contracts.layer_effects import MotionBlur, Opacity
from clipflow.contracts.lens_flare import FlareSample, LensFlareEffect
from clipflow.contracts.light_effects import LightEffect, LightSample
from clipflow.contracts.light_leaks import LeakSample, LightLeaksEffect
from clipflow.contracts.light_rays import LightRaysEffect, RaySample
from clipflow.contracts.light_sweep import LightSweepEffect, SweepSample
from clipflow.contracts.mask import Mask, MaskSample
from clipflow.contracts.mesh_warp import MeshSample, MeshWarpEffect
from clipflow.contracts.parameter_links import ControlName, ParameterLink, bind_parameter
from clipflow.contracts.polar_coordinates import PolarCoordinatesEffect, PolarSample
from clipflow.contracts.scalar_curve import ScalarCurve
from clipflow.contracts.stylization import (
    CartoonEffect,
    ChromaticBlurEffect,
    EdgeGlowEffect,
    EmbossEffect,
    FindEdgesEffect,
    PixelSortEffect,
    ScanlinesEffect,
    StyleSample,
)
from clipflow.contracts.transform import Transform2D, TransformSample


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


class MaskEffect(Mask):
    kind: Literal["mask"] = "mask"


class BlurEffect(Blur):
    kind: Literal["blur"] = "blur"


@dataclass(frozen=True)
class DirectionalBlurSample:
    """Keep line length in short-side fractions and clockwise angle in degrees."""

    length: float
    angle_deg: float


class DirectionalBlurEffect(BaseModel):
    """Average a line of samples across premultiplied color and alpha."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["directional_blur"] = "directional_blur"
    length: Animated = 0.04
    angle_deg: Animated = 0.0

    @field_validator("length", "angle_deg")
    @classmethod
    def validate_keys(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            cls._checked(info.field_name, number)
        return value

    @staticmethod
    def _checked(name: str, value: float) -> float:
        lo, hi = (0, 0.5) if name == "length" else (-3600, 3600)
        if not lo - 1e-12 <= value <= hi + 1e-12:
            raise ValueError(f"{name} must stay within [{lo}, {hi}].")
        return min(hi, max(lo, value))

    def sample(self, progress: float, *, width: int, height: int) -> DirectionalBlurSample:
        """Reject out-of-range Bézier excursions at the sampled progress."""
        check_canvas(width, height)
        return DirectionalBlurSample(
            self._checked("length", resolve(self.length, progress)),
            self._checked("angle_deg", resolve(self.angle_deg, progress)),
        )


@dataclass(frozen=True)
class ZoomBlurSample:
    """Store radial scale change and normalized center coordinates."""

    amount: float
    center_x: float
    center_y: float


class ZoomBlurEffect(BaseModel):
    """Average outward zooms around an animated point on the canvas."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["zoom_blur"] = "zoom_blur"
    amount: Animated = 0.08
    center_x: Animated = 0.5
    center_y: Animated = 0.5

    @field_validator("amount", "center_x", "center_y")
    @classmethod
    def validate_keys(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            cls._checked(info.field_name, number)
        return value

    @staticmethod
    def _checked(name: str, value: float) -> float:
        high = 0.75 if name == "amount" else 1.0
        if not -1e-12 <= value <= high + 1e-12:
            raise ValueError(f"{name} must stay within [0, {high}].")
        return min(high, max(0.0, value))

    def sample(self, progress: float, *, width: int, height: int) -> ZoomBlurSample:
        """Check sampled values as Bézier handles may overshoot valid keys."""
        check_canvas(width, height)
        return ZoomBlurSample(
            self._checked("amount", resolve(self.amount, progress)),
            self._checked("center_x", resolve(self.center_x, progress)),
            self._checked("center_y", resolve(self.center_y, progress)),
        )


@dataclass(frozen=True)
class SpinBlurSample:
    """Keep the full arc in degrees and the pivot in canvas fractions."""

    angle_deg: float
    center_x: float
    center_y: float


class SpinBlurEffect(BaseModel):
    """Blur along a symmetric arc without changing the layer's orientation."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["spin_blur"] = "spin_blur"
    angle_deg: Animated = 8.0
    center_x: Animated = 0.5
    center_y: Animated = 0.5

    @field_validator("angle_deg", "center_x", "center_y")
    @classmethod
    def validate_keys(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            cls._checked(info.field_name, number)
        return value

    @staticmethod
    def _checked(name: str, value: float) -> float:
        high = 360.0 if name == "angle_deg" else 1.0
        if not -1e-12 <= value <= high + 1e-12:
            raise ValueError(f"{name} must stay within [0, {high}].")
        return min(high, max(0.0, value))

    def sample(self, progress: float, *, width: int, height: int) -> SpinBlurSample:
        """Reject excursions outside the arc or canvas after sampling Bézier curves."""
        check_canvas(width, height)
        return SpinBlurSample(
            self._checked("angle_deg", resolve(self.angle_deg, progress)),
            self._checked("center_x", resolve(self.center_x, progress)),
            self._checked("center_y", resolve(self.center_y, progress)),
        )


@dataclass(frozen=True)
class SharpenSample:
    """Store Gaussian radius in short-side fractions and detail gain."""

    radius: float
    amount: float


class SharpenEffect(BaseModel):
    """Increase local contrast while retaining layer coverage."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["sharpen"] = "sharpen"
    radius: Animated = 0.002
    amount: Animated = 0.5

    @field_validator("radius", "amount")
    @classmethod
    def validate_keys(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            cls._checked(info.field_name, number)
        return value

    @staticmethod
    def _checked(name: str, value: float) -> float:
        low, high = (0.0001, 0.05) if name == "radius" else (0.0, 4.0)
        if not low - 1e-12 <= value <= high + 1e-12:
            raise ValueError(f"{name} must stay within [{low}, {high}].")
        return min(high, max(low, value))

    def sample(self, progress: float, *, width: int, height: int) -> SharpenSample:
        """Validate interpolated values including Bézier excursions."""
        check_canvas(width, height)
        return SharpenSample(
            self._checked("radius", resolve(self.radius, progress)),
            self._checked("amount", resolve(self.amount, progress)),
        )


@dataclass(frozen=True)
class CameraLensBlurSample:
    """Describe the outer aperture radius in pixels and clockwise vertex rotation."""

    radius_px: float
    blades: int
    rotation_deg: float


class CameraLensBlurEffect(BaseModel):
    """Defocus the whole layer through a circular or regular polygonal aperture."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["camera_lens_blur"] = "camera_lens_blur"
    radius: Animated = 0.01
    blades: int = Field(default=0, strict=True, ge=0, le=12)
    rotation_deg: Animated = 0.0

    @field_validator("blades")
    @classmethod
    def validate_blades(cls, value: int) -> int:
        if value in (1, 2):
            raise ValueError("Use 0 for a disk or 3 to 12 blades.")
        return value

    @field_validator("radius")
    @classmethod
    def validate_radius(cls, value: Animated) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            cls._checked(number)
        return value

    @staticmethod
    def _checked(radius: float) -> float:
        if not -1e-12 <= radius <= 0.05 + 1e-12:
            raise ValueError("Lens radius must stay within [0, 0.05] short sides.")
        return min(0.05, max(0.0, radius))

    def sample(self, progress: float, *, width: int, height: int) -> CameraLensBlurSample:
        """Evaluate aperture curves in the output canvas frame."""
        check_canvas(width, height)
        radius = self._checked(resolve(self.radius, progress)) * min(width, height)
        return CameraLensBlurSample(radius, self.blades, resolve(self.rotation_deg, progress))


@dataclass(frozen=True)
class CompoundBlurSample:
    """Store the maximum Gaussian sigma in pixels and the evaluated map source."""

    max_sigma_px: float
    blur_map: Union[MaskSample, NoiseSample, Literal["luma", "inverted_luma"]]


class CompoundBlurEffect(BaseModel):
    """Use layer luma or a geometric mask to vary blur without cutting out the layer."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["compound_blur"] = "compound_blur"
    max_sigma: Animated = 0.01
    blur_map: Union[Mask, FractalNoise, Literal["luma", "inverted_luma"]] = "luma"

    @field_validator("max_sigma")
    @classmethod
    def validate_sigma(cls, value: Animated) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            cls._checked(number)
        return value

    @staticmethod
    def _checked(value: float) -> float:
        if not -1e-12 <= value <= 0.05 + 1e-12:
            raise ValueError("max_sigma must stay within [0, 0.05] short sides.")
        return min(0.05, max(0.0, value))

    def sample(self, progress: float, *, width: int, height: int) -> CompoundBlurSample:
        """Evaluate the strength and any mask curves at the same frame."""
        check_canvas(width, height)
        sigma = self._checked(resolve(self.max_sigma, progress)) * min(width, height)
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


class BoxBlurEffect(BaseModel):
    """Average a rectangle, linking the vertical radius to the horizontal curve by default."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["box_blur"] = "box_blur"
    radius_x: Animated = 0.01
    radius_y: Optional[Animated] = None
    passes: int = Field(default=1, strict=True, ge=1, le=5)

    @field_validator("radius_x", "radius_y")
    @classmethod
    def validate_radii(cls, value: Optional[Animated]) -> Optional[Animated]:
        if value is not None:
            values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
            for number in values:
                cls._checked(number)
        return value

    @staticmethod
    def _checked(value: float) -> float:
        if not -1e-12 <= value <= 0.1 + 1e-12:
            raise ValueError("Box radius must stay within [0, 0.1] short sides.")
        return min(0.1, max(0.0, value))

    def sample(self, progress: float, *, width: int, height: int) -> BoxBlurSample:
        """Evaluate both axes in short-side units, retaining subpixel radii."""
        check_canvas(width, height)
        side = min(width, height)
        x = self._checked(resolve(self.radius_x, progress)) * side
        y = x if self.radius_y is None else self._checked(resolve(self.radius_y, progress)) * side
        return BoxBlurSample(x, y, self.passes)


MapChannel = Literal["red", "green", "blue", "luma"]


WaveShape = Literal["sine", "triangle", "square", "sawtooth"]


@dataclass(frozen=True)
class WaveSample:
    """Describe a traveling wave with a unit propagation vector and phase in cycles."""

    shape: WaveShape
    wavelength_px: float
    ux: float
    uy: float
    phase: float


_WAVE_LIMITS = {
    "amplitude": (-1, 1),
    "wavelength": (0.005, 8),
    "direction_deg": (-36000, 36000),
    "phase": (-10000, 10000),
}


def _wave_control(name: str, value: float) -> float:
    lo, hi = _WAVE_LIMITS[name]
    if not lo - 1e-12 <= value <= hi + 1e-12:
        raise ValueError(f"Wave {name} must stay within [{lo}, {hi}].")
    return min(hi, max(lo, value))


class WaveWarpEffect(BaseModel):
    """Move pixels perpendicular to a traveling wave anchored at the top-left pixel."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["wave_warp"] = "wave_warp"
    shape: WaveShape = "sine"
    amplitude: Animated = 0.02
    wavelength: Animated = 0.25
    direction_deg: Animated = 0.0
    phase: Animated = 0.0
    pin_edges: float = Field(default=0.0, strict=True, ge=0, le=0.5)
    edge: TileMode = "mirror"

    @field_validator(*_WAVE_LIMITS)
    @classmethod
    def validate_controls(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            _wave_control(info.field_name, number)
        return value

    def sample(self, progress: float, *, width: int, height: int) -> "DisplacementSample":
        """Convert short-side lengths to pixels and clockwise direction to canvas axes."""
        check_canvas(width, height)
        side = min(width, height)

        def control(name: str) -> float:
            return _wave_control(name, resolve(getattr(self, name), progress))

        angle = radians(control("direction_deg") % 360)
        ux, uy = round(cos(angle), 15), round(sin(angle), 15)
        amount = side * control("amplitude")
        wave = WaveSample(self.shape, side * control("wavelength"), ux, uy, control("phase") % 1)
        return DisplacementSample(
            asset_path=None,
            start_frame=0,
            x_px=-uy * amount,
            y_px=ux * amount,
            channel_x="red",
            channel_y="green",
            edge=self.edge,
            pin_px=side * self.pin_edges,
            wave=wave,
        )


@dataclass(frozen=True)
class DisplacementSample:
    """Store signed displacement limits in pixels and map decoding settings."""

    asset_path: Optional[str]
    start_frame: int
    x_px: float
    y_px: float
    channel_x: MapChannel
    channel_y: MapChannel
    edge: TileMode
    noise: Optional[NoiseSample] = None
    pin_px: float = 0.0
    wave: Optional[WaveSample] = None


class DisplacementEffect(BaseModel):
    """Warp a layer with a PNG or frame-indexed video, using 128 as neutral."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["displacement_map"] = "displacement_map"
    asset_path: Optional[str] = Field(default=None, min_length=1)
    noise: Optional[FractalNoise] = None
    start_frame: int = Field(default=0, strict=True, ge=0)
    amount_x: Animated = 0.02
    amount_y: Animated = 0.02
    channel_x: MapChannel = "red"
    channel_y: MapChannel = "green"
    edge: TileMode = "mirror"

    @model_validator(mode="after")
    def validate_source(self) -> "DisplacementEffect":
        if (self.asset_path is None) == (self.noise is None):
            raise ValueError("Choose exactly one displacement source: asset_path or noise.")
        if self.start_frame and (self.noise is not None or self.asset_path.lower().endswith(".png")):
            raise ValueError("Only video displacement maps support a nonzero start_frame.")
        return self

    @field_validator("amount_x", "amount_y")
    @classmethod
    def validate_amounts(cls, value: Animated) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        if any(abs(number) > 1 for number in values):
            raise ValueError("Displacement must stay within one short side.")
        return value

    def sample(self, progress: float, *, width: int, height: int) -> DisplacementSample:
        """Convert signed short-side fractions to pixels after curve evaluation."""
        check_canvas(width, height)
        x, y = resolve(self.amount_x, progress), resolve(self.amount_y, progress)
        if max(abs(x), abs(y)) > 1 + 1e-12:
            raise ValueError("Sampled displacement exceeds one short side.")
        side = min(width, height)
        return DisplacementSample(
            self.asset_path, self.start_frame, side * min(1, max(-1, x)), side * min(1, max(-1, y)),
            self.channel_x, self.channel_y, self.edge,
            self.noise.sample(progress, width=width, height=height) if self.noise else None,
        )


class TurbulentDisplaceEffect(BaseModel):
    """Warp selected axes with fractal noise and optionally anchor the canvas perimeter."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["turbulent_displace"] = "turbulent_displace"
    noise: FractalNoise = Field(default_factory=FractalNoise)
    amount: Animated = 0.02
    axis: Literal["both", "x", "y"] = "both"
    pin_edges: float = Field(default=0.0, strict=True, ge=0, le=0.5)
    edge: TileMode = "mirror"

    @field_validator("amount")
    @classmethod
    def validate_amount(cls, value: Animated) -> Animated:
        return DisplacementEffect.validate_amounts(value)

    def sample(self, progress: float, *, width: int, height: int) -> DisplacementSample:
        """Convert amplitude and border fade width from short-side fractions to pixels."""
        check_canvas(width, height)
        value = resolve(self.amount, progress)
        if abs(value) > 1 + 1e-12:
            raise ValueError("Sampled turbulence exceeds one short side.")
        side = min(width, height)
        amount = side * min(1, max(-1, value))
        return DisplacementSample(
            asset_path=None,
            start_frame=0,
            x_px=0 if self.axis == "y" else amount,
            y_px=0 if self.axis == "x" else amount,
            channel_x="red",
            channel_y="green",
            edge=self.edge,
            noise=self.noise.sample(progress, width=width, height=height),
            pin_px=side * self.pin_edges,
        )


@dataclass(frozen=True)
class TwirlSample:
    """Store clockwise twist in degrees and pixel coordinates at pixel centers."""

    angle_deg: float
    radius_px: float
    x_px: float
    y_px: float
    falloff: float
    edge: TileMode


_TWIRL_LIMITS = {
    "angle_deg": (-3600, 3600),
    "radius": (0, 8),
    "center_x": (0, 1),
    "center_y": (0, 1),
    "falloff": (0.25, 8),
}


def _twirl_control(name: str, value: float) -> float:
    lo, hi = _TWIRL_LIMITS[name]
    if not lo - 1e-12 <= value <= hi + 1e-12:
        raise ValueError(f"Twirl {name} must stay within [{lo}, {hi}].")
    return min(hi, max(lo, value))


class TwirlEffect(BaseModel):
    """Rotate pixels around a normalized pivot with a radial power falloff."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["twirl"] = "twirl"
    angle_deg: Animated = 90.0
    radius: Animated = 0.5
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    falloff: Animated = 1.5
    edge: TileMode = "mirror"

    @field_validator(*_TWIRL_LIMITS)
    @classmethod
    def validate_controls(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            _twirl_control(info.field_name, number)
        return value

    def sample(self, progress: float, *, width: int, height: int) -> TwirlSample:
        """Use the same pixel-center convention as spin blur."""
        check_canvas(width, height)

        def control(name: str) -> float:
            return _twirl_control(name, resolve(getattr(self, name), progress))

        return TwirlSample(
            control("angle_deg"),
            control("radius") * min(width, height),
            control("center_x") * width - 0.5,
            control("center_y") * height - 0.5,
            control("falloff"),
            self.edge,
        )


@dataclass(frozen=True)
class BulgeSample:
    """Store signed radial strength and pixel coordinates at pixel centers."""

    strength: float
    radius_px: float
    x_px: float
    y_px: float
    edge: TileMode


_BULGE_LIMITS = {
    "strength": (-0.95, 0.95),
    "radius": (0, 8),
    "center_x": (0, 1),
    "center_y": (0, 1),
}


def _bulge_control(name: str, value: float) -> float:
    lo, hi = _BULGE_LIMITS[name]
    if not lo - 1e-12 <= value <= hi + 1e-12:
        raise ValueError(f"Bulge {name} must stay within [{lo}, {hi}].")
    return min(hi, max(lo, value))


class BulgeEffect(BaseModel):
    """Magnify or pinch the interior of a disk with a smooth edge."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["bulge"] = "bulge"
    strength: Animated = 0.4
    radius: Animated = 0.5
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    edge: TileMode = "mirror"

    @field_validator(*_BULGE_LIMITS)
    @classmethod
    def validate_controls(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            _bulge_control(info.field_name, number)
        return value

    def sample(self, progress: float, *, width: int, height: int) -> BulgeSample:
        """Use the same pixel-center convention as zoom blur."""
        check_canvas(width, height)

        def control(name: str) -> float:
            return _bulge_control(name, resolve(getattr(self, name), progress))

        return BulgeSample(
            control("strength"),
            control("radius") * min(width, height),
            control("center_x") * width - 0.5,
            control("center_y") * height - 0.5,
            self.edge,
        )


@dataclass(frozen=True)
class RippleSample:
    """Store wave geometry in pixels and phase in cycles."""

    amplitude_px: float
    wavelength_px: float
    phase: float
    radius_px: float
    x_px: float
    y_px: float
    edge: TileMode


_RIPPLE_LIMITS = {
    "amplitude": (-1, 1),
    "wavelength": (0.005, 8),
    "phase": (-10000, 10000),
    "radius": (0, 8),
    "center_x": (0, 1),
    "center_y": (0, 1),
}


def _ripple_control(name: str, value: float) -> float:
    lo, hi = _RIPPLE_LIMITS[name]
    if not lo - 1e-12 <= value <= hi + 1e-12:
        raise ValueError(f"Ripple {name} must stay within [{lo}, {hi}].")
    return min(hi, max(lo, value))


class RippleEffect(BaseModel):
    """Displace pixels along radial rays with a traveling sinusoid."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["ripple"] = "ripple"
    amplitude: Animated = 0.015
    wavelength: Animated = 0.2
    phase: Animated = 0.0
    radius: Animated = 0.5
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    edge: TileMode = "mirror"

    @field_validator(*_RIPPLE_LIMITS)
    @classmethod
    def validate_controls(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            _ripple_control(info.field_name, number)
        return value

    def sample(self, progress: float, *, width: int, height: int) -> RippleSample:
        """Use the same pixel-center convention as zoom blur."""
        check_canvas(width, height)

        def control(name: str) -> float:
            return _ripple_control(name, resolve(getattr(self, name), progress))

        return RippleSample(
            control("amplitude") * min(width, height),
            control("wavelength") * min(width, height),
            control("phase") % 1,
            control("radius") * min(width, height),
            control("center_x") * width - 0.5,
            control("center_y") * height - 0.5,
            self.edge,
        )


@dataclass(frozen=True)
class OpticsSample:
    """Store a sampled field of view, scale compensation and pivot in pixels."""

    mode: Literal["fisheye", "reverse"]
    fov_deg: float
    compensation: float
    x_px: float
    y_px: float
    edge: TileMode


_OPTICS_LIMITS = {
    "fov_deg": (0, 160),
    "compensation": (0, 1),
    "center_x": (0, 1),
    "center_y": (0, 1),
}


def _optics_control(name: str, value: float) -> float:
    lo, hi = _OPTICS_LIMITS[name]
    if not lo - 1e-12 <= value <= hi + 1e-12:
        raise ValueError(f"Optics {name} must stay within [{lo}, {hi}].")
    return min(hi, max(lo, value))


class OpticsEffect(BaseModel):
    """Apply an equidistant fisheye projection or its inverse."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["optics_compensation"] = "optics_compensation"
    mode: Literal["fisheye", "reverse"] = "fisheye"
    fov_deg: Animated = 75.0
    compensation: Animated = 1.0
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    edge: TileMode = "mirror"

    @field_validator(*_OPTICS_LIMITS)
    @classmethod
    def validate_controls(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            _optics_control(info.field_name, number)
        return value

    def sample(self, progress: float, *, width: int, height: int) -> OpticsSample:
        """Use the same pixel-center convention as zoom blur."""
        check_canvas(width, height)

        def control(name: str) -> float:
            return _optics_control(name, resolve(getattr(self, name), progress))

        return OpticsSample(
            self.mode,
            control("fov_deg"),
            control("compensation"),
            control("center_x") * width - 0.5,
            control("center_y") * height - 0.5,
            self.edge,
        )


@dataclass(frozen=True)
class MirrorSample:
    """Store reflection direction, blend amount and pivot in pixel coordinates."""

    angle_deg: float
    amount: float
    x_px: float
    y_px: float
    edge: TileMode


_MIRROR_LIMITS = {
    "angle_deg": (-36000, 36000),
    "amount": (0, 1),
    "center_x": (0, 1),
    "center_y": (0, 1),
}


def _mirror_control(name: str, value: float) -> float:
    lo, hi = _MIRROR_LIMITS[name]
    if not lo - 1e-12 <= value <= hi + 1e-12:
        raise ValueError(f"Mirror {name} must stay within [{lo}, {hi}].")
    return min(hi, max(lo, value))


class MirrorEffect(BaseModel):
    """Reflect the source half-plane along a clockwise normal from screen right."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["mirror"] = "mirror"
    angle_deg: Animated = 0.0
    amount: Animated = 1.0
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    edge: TileMode = "mirror"

    @field_validator(*_MIRROR_LIMITS)
    @classmethod
    def validate_controls(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            _mirror_control(info.field_name, number)
        return value

    def sample(self, progress: float, *, width: int, height: int) -> MirrorSample:
        """Resolve the line pivot and controls at the current layer time."""
        check_canvas(width, height)

        def control(name: str) -> float:
            return _mirror_control(name, resolve(getattr(self, name), progress))

        return MirrorSample(
            control("angle_deg"),
            control("amount"),
            control("center_x") * width - 0.5,
            control("center_y") * height - 0.5,
            self.edge,
        )


class OpacityEffect(Opacity):
    kind: Literal["opacity"] = "opacity"


PlainEffect = Union[
    TransformEffect, MotionTileEffect, CameraShakeEffect, MaskEffect, BlurEffect,
    DirectionalBlurEffect, ZoomBlurEffect, SpinBlurEffect, SharpenEffect, CameraLensBlurEffect,
    CompoundBlurEffect, BoxBlurEffect, DisplacementEffect, TurbulentDisplaceEffect,
    WaveWarpEffect, TwirlEffect, BulgeEffect, RippleEffect, OpticsEffect,
    CornerPinEffect, BezierWarpEffect, PolarCoordinatesEffect, MeshWarpEffect,
    MirrorEffect, ChromaticAberrationEffect, LightRaysEffect, LightSweepEffect,
    GradientRampEffect, FourColorGradientEffect, GridEffect, CheckerboardEffect,
    ChromaticBlurEffect, EdgeGlowEffect, FindEdgesEffect, EmbossEffect, PixelSortEffect, ScanlinesEffect, CartoonEffect,
    LensFlareEffect, LightLeaksEffect, LightEffect, FractalNoise, OpacityEffect,
]


class _Node(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str = Field(min_length=1, max_length=80, pattern=r"\S")


class ApplyNode(_Node):
    """Process the stack input or one earlier result."""

    kind: Literal["apply"] = "apply"
    source: str = "input"
    effect: Annotated[PlainEffect, Field(discriminator="kind")]

    @property
    def inputs(self) -> Tuple[str, ...]:
        return (self.source,)


class MergeNode(_Node):
    """Place the foreground over the background with independent opacity."""

    kind: Literal["merge"] = "merge"
    background: str
    foreground: str
    blend_mode: BlendMode = "normal"
    opacity: Strength = 1.0

    @property
    def inputs(self) -> Tuple[str, ...]:
        return self.background, self.foreground


GraphNode = Annotated[Union[ApplyNode, MergeNode], Field(discriminator="kind")]


class EffectGraph(BaseModel):
    """Evaluate ordered spatial nodes once per shutter pose. The last node is the output."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["effect_graph"] = "effect_graph"
    nodes: Tuple[GraphNode, ...] = Field(min_length=1, max_length=32)
    controllers: dict[ControlName, Animated] = Field(default_factory=dict, exclude_if=lambda v: not v)
    links: Tuple[ParameterLink, ...] = Field(default=(), exclude_if=lambda v: not v)

    def resolved_nodes(
        self, progress: float = 0.0, transform_progress: Optional[float] = None, *, frame_count: Optional[int] = None
    ) -> Tuple[GraphNode, ...]:
        """Return ordinary nodes with expressions sampled on each target clock."""
        return self._resolve(progress, transform_progress, frame_count)

    def _resolve(
        self, progress: Optional[float], transform_progress: Optional[float], frame_count: Optional[int]
    ) -> Tuple[GraphNode, ...]:
        if not self.links:
            return self.nodes
        nodes = {node.id: node for node in self.nodes}
        targets = set()
        for link in self.links:
            key = (link.node, link.parameter)
            if key in targets:
                raise ValueError(f"Duplicate parameter target: {key}")
            targets.add(key)
            if link.controller not in self.controllers or link.node not in nodes:
                raise ValueError(f"Unknown controller or node: {link.controller}, {link.node}")
            node = nodes[link.node]
            control = self.controllers[link.controller]
            target = node.effect if isinstance(node, ApplyNode) else node
            if not link.expression and (progress is None or not link.offset_frames):
                value = link.mapped(control)
            elif progress is None:
                value, other = link.limits(control)
                bind_parameter(target, link.parameter, other)
            else:
                clock = _sample_clock(target, progress, transform_progress)
                value = link.sample_expression(control, clock, frame_count=frame_count)
            bound = bind_parameter(target, link.parameter, value)
            nodes[link.node] = node.model_copy(update={"effect": bound}) if isinstance(node, ApplyNode) else bound
        return tuple(nodes.values())

    @model_validator(mode="after")
    def validate_links(self) -> "EffectGraph":
        seen = {"input"}
        used = set()
        for node in self.nodes:
            if node.id in seen:
                raise ValueError(f"Duplicate or reserved graph ID: {node.id}")
            if not seen.issuperset(node.inputs):
                raise ValueError(f"{node.id} requires input or an earlier graph node.")
            if isinstance(node, ApplyNode) and isinstance(node.effect, DisplacementEffect) and node.effect.asset_path:
                raise ValueError("Graph displacement requires a procedural map.")
            seen.add(node.id)
            used.update(node.inputs)
        if seen - used != {self.nodes[-1].id}:
            raise ValueError("All graph nodes must contribute to the last node.")
        self._resolve(None, None, None)
        return self


@dataclass(frozen=True)
class GraphSample:
    graph: EffectGraph
    progress: float
    transform_progress: Optional[float]
    frame_count: Optional[int] = None


Effect = Annotated[Union[PlainEffect, EffectGraph], Field(discriminator="kind")]
LayerSample = Union[
    GraphSample,
    TransformSample, MotionTileSample, MaskSample, BlurSample, DirectionalBlurSample, ZoomBlurSample,
    SpinBlurSample, SharpenSample, CameraLensBlurSample, CompoundBlurSample, BoxBlurSample,
    DisplacementSample, TwirlSample, BulgeSample, RippleSample, OpticsSample,
    CornerPinSample, BezierWarpSample, PolarSample, MeshSample, MirrorSample, AberrationSample,
    StyleSample, GeneratorSample, FlareSample, LeakSample, RaySample, SweepSample, LightSample, NoiseSample, float,
]


def _sample_clock(effect, progress: float, transform_progress: Optional[float]) -> float:
    if isinstance(effect, (TransformEffect, MotionTileEffect, CameraShakeEffect)) and transform_progress is not None:
        return transform_progress
    return progress


def sample_leaf(
    effect: PlainEffect, progress: float, width: int, height: int, transform_progress: Optional[float]
) -> LayerSample:
    """Use the same shutter clock for transforms in branches and sequential stacks."""
    if isinstance(effect, OpacityEffect):
        return effect.sample(progress)
    progress = _sample_clock(effect, progress, transform_progress)
    return effect.sample(progress, width=width, height=height)


class EffectStack(BaseModel):
    """Apply effects in order on a fixed canvas, preserving repeated operations.

    For motion blur, average the premultiplied results of complete passes over
    the same picture. Only transform progress varies between shutter samples.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    effects: Tuple[Effect, ...] = ()
    motion_blur: MotionBlur = MotionBlur()

    def sample(
        self, progress: float, *, width: int, height: int, transform_progress: Optional[float] = None,
        frame_count: Optional[int] = None,
    ) -> Tuple[LayerSample, ...]:
        """Evaluate one pass, optionally at a separate normalized shutter position."""
        check_canvas(width, height)
        check_progress(progress)
        if transform_progress is not None:
            check_progress(transform_progress)
        return tuple(
            GraphSample(effect, progress, transform_progress, frame_count)
            if isinstance(effect, EffectGraph)
            else sample_leaf(effect, progress, width, height, transform_progress)
            for effect in self.effects
        )
