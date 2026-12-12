"""Preview primary corrections, gradient maps and RGB curves on SDR BT.709 footage."""
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Union

import numpy as np

from clipflow.rendering.bloom import Bloom
from clipflow.rendering.glow import Glow
from clipflow.rendering.grain import FilmGrain
from clipflow.rendering.luma import LumaMask
from clipflow.rendering.selective import ColorMask, Selections, apply_selective
from clipflow.rendering.vignette import Vignette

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
    for name, points in (curves or {}).items():
        if name not in ("master", "red", "green", "blue"):
            raise ValueError("Unknown curve channel")
        if not 2 <= len(points) <= 33 or any(len(p) != 2 or not all(0 <= v <= 1 for v in p) for p in points):
            raise ValueError("Expected 2 to 33 normalized [input, output] pairs")
        if points[0][0] != 0 or points[-1][0] != 1 or any(a[0] >= b[0] for a, b in zip(points, points[1:])):
            raise ValueError("Curve inputs must increase from 0 to 1")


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
    rgb: np.ndarray, gradient: Optional[list[str]], mix: float, curves: Optional[Curves] = None,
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
    with TemporaryDirectory(dir=output.parent) as temp:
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
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-n", "-ss", str(start), "-i", str(video.resolve()),
            "-t", str(end - start), "-map", f"0:{stream_index}", "-map", "0:a:0?",
            "-vf", ",".join(filters), "-fps_mode", "passthrough", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "15", "-colorspace", "bt709", "-color_range", "tv",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", "preview.mp4",
        ], cwd=work, capture_output=True, check=True, timeout=180)
        (work / "preview.mp4").rename(output)
