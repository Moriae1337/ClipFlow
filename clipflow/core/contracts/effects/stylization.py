"""Sample editable edge, relief, raster and cartoon operations."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from clipflow.core.contracts.effects.effect_sampling import Animated, Bounded, check_canvas
from clipflow.core.contracts.effects.lights import Control, bounds

_EDGE = {
    "smooth": Control(0.001, 0, 0.025, "sigma in short sides"),
    "threshold": Control(0.05, 0, 1, "normalized luma gradient"),
    "gain": Control(4, 0, 32, "gradient gain"),
}
STYLE_CONTROLS = {
    "chromatic_blur": {
        "red": Control(0.012, 0, 0.25, "sigma in short sides"),
        "green": Control(0, 0, 0.25, "sigma in short sides"),
        "blue": Control(0.025, 0, 0.25, "sigma in short sides"),
    },
    "edge_glow": {
        **_EDGE,
        "radius": Control(0.012, 0, 0.25, "sigma in short sides"),
        "intensity": Control(1, 0, 8, "gain"),
    },
    "find_edges": _EDGE,
    "emboss": {
        "smooth": _EDGE["smooth"],
        "angle_deg": Control(135, -36000, 36000, "clockwise degrees"),
        "depth": Control(2, -16, 16, "signed gain"),
        "color_mix": Control(0, 0, 1, "source color fraction"),
    },
    "pixel_sort": {
        "threshold": Control(0.2, 0, 1, "minimum normalized Rec.709 luma"),
        "mix": Control(1, 0, 1),
    },
    "scanlines": {
        "period": Control(5, 2, 256, "output pixels per cycle"),
        "phase": Control(0, -10000, 10000, "cycles"),
        "angle_deg": Control(0, -36000, 36000, "clockwise degrees"),
        "intensity": Control(0.55, 0, 1, "peak attenuation"),
    },
    "cartoon": {
        **_EDGE,
        "smooth": Control(0.004, 0, 0.025, "sigma in short sides"),
        "levels": Control(7, 2, 256, "rounded levels per channel"),
        "ink": Control(0.9, 0, 1, "outline strength"),
    },
}


@dataclass(frozen=True)
class StyleSample:
    """Stylization settings on one frame."""

    kind: str
    params: dict[str, float]
    invert: bool
    tint: str
    axis: Literal["x", "y"] = "x"


class _Style(Bounded):
    if TYPE_CHECKING:
        kind: str  # Every style names its own; the schema shows that one only.

    def sample(self, progress: float, *, width: int, height: int) -> StyleSample:
        """Resolve scalar curves on the local operation clock."""
        check_canvas(width, height)
        params = {name: self.at(name, progress) for name in self.limits}
        return StyleSample(
            self.kind, params, getattr(self, "invert", False), getattr(self, "tint", "#000000"),
            getattr(self, "axis", "x"),
        )


class FindEdgesEffect(_Style):
    """Extract luma edges as a grayscale image."""

    kind: Literal["find_edges"] = "find_edges"
    smooth: Animated = 0.001
    threshold: Animated = 0.05
    gain: Animated = 4.0
    invert: bool = Field(default=False, strict=True)
    limits = bounds(STYLE_CONTROLS["find_edges"])


class EmbossEffect(_Style):
    """Shade the directional derivative of luma."""

    kind: Literal["emboss"] = "emboss"
    smooth: Animated = 0.001
    angle_deg: Animated = 135.0
    depth: Animated = 2.0
    color_mix: Animated = 0.0
    limits = bounds(STYLE_CONTROLS["emboss"])


class PixelSortEffect(_Style):
    """Sort visible runs by luma while retaining destination coverage."""

    kind: Literal["pixel_sort"] = "pixel_sort"
    threshold: Animated = 0.2
    mix: Animated = 1.0
    axis: Literal["x", "y"] = "x"
    invert: bool = Field(default=False, strict=True)
    limits = bounds(STYLE_CONTROLS["pixel_sort"])


class ScanlinesEffect(_Style):
    """Attenuate the picture with periodic raster lines."""

    kind: Literal["scanlines"] = "scanlines"
    period: Animated = 5.0
    phase: Animated = 0.0
    angle_deg: Animated = 0.0
    intensity: Animated = 0.55
    limits = bounds(STYLE_CONTROLS["scanlines"])


class CartoonEffect(_Style):
    """Quantize softened colors and ink their luma boundaries."""

    kind: Literal["cartoon"] = "cartoon"
    smooth: Animated = 0.004
    threshold: Animated = 0.05
    gain: Animated = 4.0
    levels: Animated = 7.0
    ink: Animated = 0.9
    tint: str = Field(default="#000000", pattern=r"^#[0-9a-fA-F]{6}$")
    limits = bounds(STYLE_CONTROLS["cartoon"])


class ChromaticBlurEffect(_Style):
    """Diffuse channels independently in fractions of the short side."""

    kind: Literal["chromatic_blur"] = "chromatic_blur"
    red: Animated = 0.012
    green: Animated = 0.0
    blue: Animated = 0.025
    limits = bounds(STYLE_CONTROLS["chromatic_blur"])


class EdgeGlowEffect(_Style):
    """Screen tinted luma contours and a soft halo over the input."""

    kind: Literal["edge_glow"] = "edge_glow"
    smooth: Animated = 0.001
    threshold: Animated = 0.05
    gain: Animated = 4.0
    radius: Animated = 0.012
    intensity: Animated = 1.0
    tint: str = Field(default="#72ECFF", pattern=r"^#[0-9a-fA-F]{6}$")
    limits = bounds(STYLE_CONTROLS["edge_glow"])
