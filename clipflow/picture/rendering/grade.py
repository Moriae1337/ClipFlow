"""Color grade: corrections, luma and hue limits, glow, bloom, grain and vignette on SDR video."""

import math
import re
from dataclasses import dataclass
from typing import Literal, Mapping, Optional, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.core.contracts.effects.compositing import validate_curves

_GRADE_CONFIG = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
_LUMA = np.array([0.2126, 0.7152, 0.0722])


class LumaMask(BaseModel):
    """Keep full correction from low to high and fade outside by feather."""

    model_config = _GRADE_CONFIG

    low: float = Field(ge=0, le=1)
    high: float = Field(ge=0, le=1)
    feather: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def check_range(self) -> "LumaMask":
        """Reject inverted ranges."""
        if self.low > self.high:
            raise ValueError("Expected low <= high")
        return self


class _HueRange(BaseModel):
    """Select original hues using a soft angular range and chroma floor."""

    model_config = _GRADE_CONFIG

    hue: float = Field(ge=0, lt=360)
    radius: float = Field(default=8, ge=0, le=180)
    feather: float = Field(default=8, gt=0, le=180)
    min_chroma: float = Field(default=0.08, ge=0, lt=1)

    def hue_weights(self, hue: np.ndarray, chroma: np.ndarray) -> np.ndarray:
        """Use the shortest hue distance across the red wraparound."""
        distance = np.abs((hue - self.hue + 180) % 360 - 180)
        weight = _smooth((self.radius + self.feather - distance) / self.feather)
        weight *= _smooth((chroma - self.min_chroma) / min(0.08, 1 - self.min_chroma))
        return weight


class ColorMask(_HueRange):
    """Limit the entire grade to a source hue range."""


class SelectiveColor(_HueRange):
    """Select a source hue in degrees, optionally restore source RGB, then adjust HSL."""

    restore: float = Field(default=0, ge=0, le=1)
    hue_shift: float = Field(default=0, ge=-180, le=180)
    saturation: float = Field(default=1, ge=0, le=2)
    lightness: float = Field(default=0, ge=-1, le=1)


Selections = Optional[list[SelectiveColor]]


def _smooth(x: np.ndarray) -> np.ndarray:
    """Ease from zero to one with flat endpoints."""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _hls(rgb: np.ndarray) -> np.ndarray:
    """Convert normalized RGB triplets to OpenCV HLS with hue in degrees."""
    import cv2

    return cv2.cvtColor(rgb.astype(np.float32)[None, :, :], cv2.COLOR_RGB2HLS)[0]


def apply_selective(source: np.ndarray, graded: np.ndarray, rules: list[SelectiveColor]) -> np.ndarray:
    """Apply rules in order, always measuring hue and chroma on the original cube."""
    import cv2

    hue = _hls(source)[:, 0]
    chroma = np.ptp(source, axis=1)
    result = graded.copy()
    for rule in rules:
        weight = rule.hue_weights(hue, chroma)
        active = weight > 0
        if not active.any():
            continue
        current = result[active]
        target = current + rule.restore * (source[active] - current)
        if rule.hue_shift or rule.saturation != 1 or rule.lightness:
            values = _hls(target)
            values[:, 0] = (values[:, 0] + rule.hue_shift) % 360
            values[:, 1] = np.clip(values[:, 1] + rule.lightness, 0, 1)
            values[:, 2] = np.clip(values[:, 2] * rule.saturation, 0, 1)
            target = cv2.cvtColor(values[None, :, :], cv2.COLOR_HLS2RGB)[0].clip(0, 1)
        result[active] = current + weight[active, None] * (target - current)
    return result


class Bloom(BaseModel):
    """Blur graded highlights and composite them over the unblurred picture."""

    model_config = _GRADE_CONFIG

    threshold: float = Field(default=0.46, ge=0, lt=1)
    intensity: float = Field(default=0.35, ge=0, le=1)
    radius: float = Field(default=14, gt=0, le=256)
    softness: float = Field(default=0.18, gt=0, le=1)
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")
    blend_mode: Literal["screen", "add"] = "screen"


class Glow(BaseModel):
    """Select source hues in degrees and spread a tinted halo in output pixels."""

    model_config = _GRADE_CONFIG

    hue: float = Field(ge=0, lt=360)
    hue_radius: float = Field(default=7, ge=0, le=180)
    feather: float = Field(default=8, gt=0, le=180)
    min_chroma: float = Field(default=0.18, ge=0, lt=1)
    radius: float = Field(default=20, gt=0, le=256)
    intensity: float = Field(default=0.8, ge=0, le=1)
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")
    blend_mode: Literal["screen", "add"] = "screen"


class FilmGrain(BaseModel):
    """Set grain strength and size, with separate luma gains at black and white."""

    model_config = _GRADE_CONFIG

    intensity: float = Field(default=0.25, ge=0, le=1)
    size: Literal[1, 2, 3] = 1
    monochrome: bool = True
    shadows: float = Field(default=1, ge=0, le=1)
    highlights: float = Field(default=0.45, ge=0, le=1)
    seed: int = Field(default=43, ge=0, le=2147483647, strict=True)


class Vignette(BaseModel):
    """Keep a clear center and smoothly darken the outer part of the picture."""

    model_config = _GRADE_CONFIG

    center_x: float = Field(default=0.5, ge=0, le=1)
    center_y: float = Field(default=0.5, ge=0, le=1)
    shape: Literal["ellipse", "circle"] = "ellipse"
    radius: float = Field(default=0.45, ge=0, le=2)
    feather: float = Field(default=0.8, gt=0, le=2)
    intensity: float = Field(default=0.45, ge=0, le=1)


Curves = dict[str, list[list[float]]]


@dataclass(frozen=True)
class PrimaryGrade:
    """Apply exposure in stops, then contrast and saturation on encoded BT.709 RGB."""

    exposure: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0

    def __post_init__(self):
        if not -3 <= self.exposure <= 3:
            raise ValueError("Expected exposure between -3 and 3 stops")
        if not 0 <= self.contrast <= 2 or not 0 <= self.saturation <= 2:
            raise ValueError("Expected contrast and saturation between 0 and 2")

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        """Return corrected RGB cube samples, clipping once after all three adjustments."""
        if self.exposure:
            linear = np.where(rgb < 0.081, rgb / 4.5, ((rgb + 0.099) / 1.099) ** (1 / 0.45))
            linear *= 2 ** self.exposure
            rgb = np.where(linear < 0.018, linear * 4.5, 1.099 * linear ** 0.45 - 0.099)
        if self.contrast != 1:
            rgb = (rgb - 0.5) * self.contrast + 0.5
        if self.saturation != 1:
            y = (rgb @ _LUMA)[:, None]
            rgb = y + self.saturation * (rgb - y)
        return rgb.clip(0, 1)


NEUTRAL = PrimaryGrade()


def validate_grade(
    gradient: Optional[list[str]], mix: float, curves: Optional[Curves] = None, primary: PrimaryGrade = NEUTRAL,
    selective: Selections = None, bloom: Optional[Bloom] = None,
    glow: Optional[Glow] = None, grain: Optional[FilmGrain] = None,
    vignette: Optional[Vignette] = None,
) -> None:
    """Check gradient stops, blend strength and normalized piecewise-linear curves."""
    if selective and len(selective) > 8:
        raise ValueError("Expected at most 8 selective color rules")
    if (gradient is None and not curves and primary == NEUTRAL and not selective
            and bloom is None and glow is None and grain is None and vignette is None):
        raise ValueError("Supply a primary correction, gradient, curve, selective rule, bloom, glow, grain or vignette")
    if gradient is not None and (
        not 2 <= len(gradient) <= 8 or any(not re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in gradient)
    ):
        raise ValueError("Expected 2 to 8 #RRGGBB colors from shadows to highlights")
    if not math.isfinite(mix) or not 0 <= mix <= 1:
        raise ValueError("Expected mix between 0 and 1")
    validate_curves(curves or {})


def map_rgb(
    rgb: np.ndarray, gradient: Optional[Sequence[str]], mix: float, curves: Optional[Mapping[str, Sequence]] = None,
) -> np.ndarray:
    """Apply the grade to normalized RGB rows without changing the input array."""
    source = rgb
    if gradient and mix:
        stops = np.array([list(bytes.fromhex(c[1:])) for c in gradient]) / 255
        luma = rgb @ _LUMA
        knots = np.linspace(0, 1, len(stops))
        mapped = np.column_stack([np.interp(luma, knots, channel) for channel in stops.T])
        rgb = (1 - mix) * rgb + mix * mapped
    if curves:
        if "master" in curves:
            rgb = np.interp(rgb, *np.asarray(curves["master"]).T)
        elif rgb is source:
            # Only per-channel curves write in place. Preserve the original pixels.
            rgb = rgb.copy()
        for i, name in enumerate(("red", "green", "blue")):
            if name in curves:
                rgb[:, i] = np.interp(rgb[:, i], *np.asarray(curves[name]).T)
    return rgb
