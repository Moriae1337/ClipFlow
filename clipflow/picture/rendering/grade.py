"""Color grade: corrections, luma and hue limits, glow, bloom, grain and vignette on SDR video."""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Optional, Sequence, Union

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.core import processes
from clipflow.core.contracts.effects.compositing import validate_curves
from clipflow.core.files import StagingDirectory


class LumaMask(BaseModel):
    """Keep full correction from low to high and fade outside by feather."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    low: float = Field(ge=0, le=1)
    high: float = Field(ge=0, le=1)
    feather: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def check_range(self) -> "LumaMask":
        """Reject inverted ranges."""
        if self.low > self.high:
            raise ValueError("Expected low <= high")
        return self

    def weights(self, source: np.ndarray) -> np.ndarray:
        """Return one blend weight per original RGB triplet."""
        y = source @ np.array([0.2126, 0.7152, 0.0722])
        distance = np.maximum(self.low - y, y - self.high)
        t = np.clip(1 - distance / self.feather, 0, 1)
        return (t * t * (3 - 2 * t))[:, None]


class _HueRange(BaseModel):
    """Select original hues using a soft angular range and chroma floor."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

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

    def weights(self, source: np.ndarray) -> np.ndarray:
        """Return a column of weights for original RGB samples."""
        return self.hue_weights(_hls(source)[:, 0], np.ptp(source, axis=1))[:, None]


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

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    threshold: float = Field(default=0.46, ge=0, lt=1)
    intensity: float = Field(default=0.35, ge=0, le=1)
    radius: float = Field(default=14, gt=0, le=256)
    softness: float = Field(default=0.18, gt=0, le=1)
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")
    blend_mode: Literal["screen", "add"] = "screen"

    def highlights(self, rgb: np.ndarray) -> np.ndarray:
        """Extract and tint highlights from normalized BT.709 RGB triplets."""
        y = rgb @ np.array([0.2126, 0.7152, 0.0722])
        t = np.clip((y - self.threshold) / min(self.softness, 1 - self.threshold), 0, 1)
        weight = t * t * (3 - 2 * t)
        tint = np.frombuffer(bytes.fromhex(self.tint[1:]), dtype=np.uint8) / 255
        return rgb * weight[:, None] * tint


class Glow(BaseModel):
    """Select source hues in degrees and spread a tinted halo in output pixels."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    hue: float = Field(ge=0, lt=360)
    hue_radius: float = Field(default=7, ge=0, le=180)
    feather: float = Field(default=8, gt=0, le=180)
    min_chroma: float = Field(default=0.18, ge=0, lt=1)
    radius: float = Field(default=20, gt=0, le=256)
    intensity: float = Field(default=0.8, ge=0, le=1)
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")
    blend_mode: Literal["screen", "add"] = "screen"

    def emission(self, source: np.ndarray) -> np.ndarray:
        """Color the soft source selection independently of the graded image."""
        mask = ColorMask(hue=self.hue, radius=self.hue_radius, feather=self.feather, min_chroma=self.min_chroma)
        tint = np.frombuffer(bytes.fromhex(self.tint[1:]), dtype=np.uint8) / 255
        return mask.weights(source) * tint


class FilmGrain(BaseModel):
    """Set grain strength and size, with separate luma gains at black and white."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    intensity: float = Field(default=0.25, ge=0, le=1)
    size: Literal[1, 2, 3] = 1
    monochrome: bool = True
    shadows: float = Field(default=1, ge=0, le=1)
    highlights: float = Field(default=0.45, ge=0, le=1)
    seed: int = Field(default=43, ge=0, le=2147483647, strict=True)


class Vignette(BaseModel):
    """Keep a clear center and smoothly darken the outer part of the picture."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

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
            y = (rgb @ np.array([0.2126, 0.7152, 0.0722]))[:, None]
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


def _cube(
    gradient: Optional[list[str]], mix: float, curves: Optional[Curves] = None, primary: PrimaryGrade = NEUTRAL,
    selective: Selections = None, luma_mask: Optional[LumaMask] = None,
    color_mask: Optional[ColorMask] = None,
) -> np.ndarray:
    """Build a 33-point RGB cube with red varying fastest."""
    axis = np.linspace(0, 1, 33)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    rgb = np.column_stack((r.ravel(), g.ravel(), b.ravel()))
    return map_rgb(rgb, gradient, mix, curves, primary, selective, luma_mask, color_mask)


def map_rgb(
    rgb: np.ndarray, gradient: Optional[Sequence[str]], mix: float, curves: Optional[Mapping[str, Sequence]] = None,
    primary: PrimaryGrade = NEUTRAL, selective: Selections = None, luma_mask: Optional[LumaMask] = None,
    color_mask: Optional[ColorMask] = None,
) -> np.ndarray:
    """Apply the grade to normalized RGB rows without changing the input array."""
    if curves and primary == NEUTRAL and not (gradient and mix):
        rgb = rgb.copy()
    # Per-channel curves can overwrite the original RGB samples in place.
    source = rgb.copy() if selective or luma_mask or color_mask else rgb
    if primary != NEUTRAL:
        rgb = primary.apply(rgb)
    if gradient and mix:
        stops = np.array([list(bytes.fromhex(c[1:])) for c in gradient]) / 255
        luma = rgb @ np.array([0.2126, 0.7152, 0.0722])
        knots = np.linspace(0, 1, len(stops))
        mapped = np.column_stack([np.interp(luma, knots, channel) for channel in stops.T])
        rgb = (1 - mix) * rgb + mix * mapped
    if curves:
        if "master" in curves:
            rgb = np.interp(rgb, *np.asarray(curves["master"]).T)
        for i, name in enumerate(("red", "green", "blue")):
            if name in curves:
                rgb[:, i] = np.interp(rgb[:, i], *np.asarray(curves[name]).T)
    if selective:
        rgb = apply_selective(source, rgb, selective)
    if luma_mask or color_mask:
        weight = luma_mask.weights(source) if luma_mask else 1.0
        if color_mask:
            weight = weight * color_mask.weights(source)
        rgb = source + weight * (rgb - source)
    return rgb


def _halo_filter(
    work: Path, effect: Union[Bloom, Glow], base_filter: str = "",
) -> str:
    """Split before the base filter so Glow can key off the original RGB."""
    rgb = _cube(None, 0)
    if isinstance(effect, Glow):
        name, light = "glow", effect.emission(rgb)
    else:
        name, light = "bloom", effect.highlights(rgb)
    np.savetxt(work / f"{name}.cube", light, fmt="%.8f", header="LUT_3D_SIZE 33", comments="")
    mode = "addition" if effect.blend_mode == "add" else "screen"
    base = f"[{name}_base]"
    branch = f"[{name}_input][{name}_light];[{name}_input]{base_filter}{base};" if base_filter else (
        f"{base}[{name}_light];"
    )
    return (
        f"split=2{branch}[{name}_light]lut3d={name}.cube:interp=tetrahedral,"
        f"gblur=sigma={effect.radius}:steps=3[{name}_halo];"
        f"{base}[{name}_halo]blend=all_mode={mode}:all_opacity={effect.intensity}"
    )


def _bloom_filter(work: Path, bloom: Bloom) -> str:
    """Extract highlights from the already graded picture."""
    return _halo_filter(work, bloom)


def _vignette_filter(effect: Vignette) -> str:
    """Build one static falloff mask and reuse it for every float RGB frame."""
    width, height = ("W", "H") if effect.shape == "ellipse" else ("min(W,H)",) * 2
    dx = f"2*(X+0.5-{effect.center_x}*W)/{width}"
    dy = f"2*(Y+0.5-{effect.center_y}*H)/{height}"
    mask = (
        f"st(0,clip((hypot({dx},{dy})-{effect.radius})/{effect.feather},0,1));"
        f"1-{effect.intensity}*ld(0)*ld(0)*(3-2*ld(0))"
    )
    # Unspecified geq planes would retain the first frame's color values.
    return (
        "split=2[scene][field];[field]trim=end_frame=1,"
        f"geq=r='{mask}':g='{mask}':b='{mask}'[falloff];"
        "[scene][falloff]blend=all_mode=multiply:repeatlast=1"
    )


def _grain_filter(grain: FilmGrain) -> str:
    """Generate moving grain separately so the picture never passes through the blur."""
    # Compensate for variance lost to Gaussian smoothing on a neutral 8-bit field.
    gain = grain.intensity * (0.48, 0.73, 1.43)[grain.size - 1]
    # FFmpeg 8.1 ignores per-plane seeds in this filter configuration.
    channels = "c0s=72:c0f=t" if grain.monochrome else "alls=72:allf=t"
    noise = f"noise={channels}:all_seed={grain.seed}"
    if grain.size > 1:
        noise += f",gblur=sigma={(grain.size - 1) / 2}:steps=3"
    tone = f"({grain.shadows}+({grain.highlights}-{grain.shadows})*clip((x-16)/219,0,1))"
    luma = f"clip(round(x+(y-128)*{gain}*{tone}),16,235)"
    chroma = "x" if grain.monochrome else f"clip(round(x+(y-128)*{gain * 0.35}),16,240)"
    return (
        "split=2[clean][texture];[texture]lutyuv=y=128:u=128:v=128,"
        f"{noise}[grain];[clean][grain]lut2=c0='{luma}':c1='{chroma}':c2='{chroma}'"
    )


def render_grade_preview(
    video: Path, output: Path, *, stream_index: int, color_range: str, start: float, end: float,
    gradient: Optional[list[str]], mix: float, curves: Optional[Curves] = None,
    primary: PrimaryGrade = NEUTRAL,
    selective: Selections = None, luma_mask: Optional[LumaMask] = None,
    color_mask: Optional[ColorMask] = None, bloom: Optional[Bloom] = None,
    glow: Optional[Glow] = None, grain: Optional[FilmGrain] = None,
    vignette: Optional[Vignette] = None,
) -> None:
    """Render a short MP4 preview from video-relative seconds into a fresh run directory."""
    validate_grade(gradient, mix, curves, primary, selective, bloom, glow, grain, vignette)
    source_range = {"tv": "limited", "pc": "full"}[color_range]
    with StagingDirectory(dir=output.parent) as temp:
        work = Path(temp)
        filters = []
        has_grade = (gradient and mix) or curves or primary != NEUTRAL or selective
        has_light = (bloom and bloom.intensity) or (glow and glow.intensity)
        if has_grade or has_light or (vignette and vignette.intensity):
            filters = [
                f"zscale=matrixin=709:rangein={source_range}:matrix=gbr:range=full",
                "format=gbrpf32le",
            ]
            picture = []
            if has_grade:
                cube = _cube(gradient, mix, curves, primary, selective, luma_mask, color_mask)
                np.savetxt(work / "grade.cube", cube, fmt="%.8f",
                           header="LUT_3D_SIZE 33", comments="")
                picture.append("lut3d=grade.cube:interp=tetrahedral")
            if bloom and bloom.intensity:
                picture.append(_bloom_filter(work, bloom))
            if glow and glow.intensity:
                filters.append(_halo_filter(work, glow, ",".join(picture)))
            else:
                filters.extend(picture)
            if vignette and vignette.intensity:
                filters.append(_vignette_filter(vignette))
            filters.append("zscale=matrixin=gbr:rangein=full:matrix=709:range=limited:dither=error_diffusion")
        elif color_range == "pc":
            filters = ["zscale=rangein=full:range=limited:dither=error_diffusion"]
        filters.append("format=yuv420p")
        if grain and grain.intensity:
            filters.append(_grain_filter(grain))
        processes.run([
            "ffmpeg", "-v", "error", "-nostdin", "-n", "-ss", str(start), "-i", str(video.resolve()),
            "-t", str(end - start), "-map", f"0:{stream_index}", "-map", "0:a:0?",
            "-vf", ",".join(filters), "-fps_mode", "passthrough", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "15", "-colorspace", "bt709", "-color_range", "tv",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", "preview.mp4",
        ], cwd=work, capture_output=True, check=True, timeout=180)
        (work / "preview.mp4").rename(output)
