"""Define canvas fills, gradients, patterns and procedural noise."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal

from pydantic import Field

from clipflow.core.contracts.effects.effect_sampling import (
    Animated,
    Bounded,
    Control,
    bounds,
    check_canvas,
    check_progress,
)

Color = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]


def _axis(default: float, axis: str) -> Control:
    return Control(default, -4, 4, f"fraction of {axis}")


_CELLS = {
    "center_x": _axis(0.5, "width"),
    "center_y": _axis(0.5, "height"),
    "cell_width": Control(0.15, 0.001, 4, "fraction of short side"),
    "cell_height": Control(0.15, 0.001, 4, "fraction of short side"),
    "angle_deg": Control(0, -36000, 36000, "clockwise degrees"),
}
GENERATOR_CONTROLS = {
    "gradient_ramp": {
        "start_x": _axis(0, "width"),
        "start_y": _axis(0.5, "height"),
        "end_x": _axis(1, "width"),
        "end_y": _axis(0.5, "height"),
    },
    "four_color_gradient": {
        "x1": _axis(0, "width"),
        "y1": _axis(0, "height"),
        "x2": _axis(1, "width"),
        "y2": _axis(0, "height"),
        "x3": _axis(0, "width"),
        "y3": _axis(1, "height"),
        "x4": _axis(1, "width"),
        "y4": _axis(1, "height"),
        "power": Control(2, 0.5, 8, "inverse distance exponent"),
    },
    "grid": {**_CELLS, "line_width": Control(0.005, 0, 1, "fraction of short side")},
    "checkerboard": _CELLS,
}


@dataclass(frozen=True)
class GeneratorSample:
    """Settings of a spatial fill on one frame."""

    kind: str
    params: dict[str, float]
    colors: tuple[str, ...]
    radial: bool


class _Generator(Bounded):
    if TYPE_CHECKING:
        kind: str  # Every generator names its own; the schema shows that one only.
    palette: ClassVar[tuple[str, ...]]

    def sample(self, progress: float, *, width: int, height: int) -> GeneratorSample:
        """Resolve scalar curves and preserve normalized coordinates for rasterization."""
        check_canvas(width, height)
        check_progress(progress)
        params = {name: self.at(name, progress) for name in self.limits}
        return GeneratorSample(
            self.kind,
            params,
            tuple(getattr(self, k) for k in self.palette),
            getattr(self, "shape", None) == "radial",
        )


class GradientRampEffect(_Generator):
    """Fill along a segment or radially from its first endpoint."""

    kind: Literal["gradient_ramp"] = "gradient_ramp"
    shape: Literal["linear", "radial"] = "linear"
    start_x: Animated = 0.0
    start_y: Animated = 0.5
    end_x: Animated = 1.0
    end_y: Animated = 0.5
    start_color: Color = "#101536"
    end_color: Color = "#F99050"
    palette = ("start_color", "end_color")
    limits = bounds(GENERATOR_CONTROLS["gradient_ramp"])


class FourColorGradientEffect(_Generator):
    """Mix four independently positioned colors in pixel space."""

    kind: Literal["four_color_gradient"] = "four_color_gradient"
    x1: Animated = 0.0
    y1: Animated = 0.0
    x2: Animated = 1.0
    y2: Animated = 0.0
    x3: Animated = 0.0
    y3: Animated = 1.0
    x4: Animated = 1.0
    y4: Animated = 1.0
    power: Animated = 2.0
    color1: Color = "#FF5C78"
    color2: Color = "#FFD17C"
    color3: Color = "#4324A9"
    color4: Color = "#15C5CF"
    palette = ("color1", "color2", "color3", "color4")
    limits = bounds(GENERATOR_CONTROLS["four_color_gradient"])


class _Cells(_Generator):
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    cell_width: Animated = 0.15
    cell_height: Animated = 0.15
    angle_deg: Animated = 0.0


class GridEffect(_Cells):
    """Paint grid lines while preserving the underlying cells."""

    kind: Literal["grid"] = "grid"
    line_width: Animated = 0.005
    color: Color = "#FFFFFF"
    palette = ("color",)
    limits = bounds(GENERATOR_CONTROLS["grid"])


class CheckerboardEffect(_Cells):
    """Alternate two colors around an animated grid intersection."""

    kind: Literal["checkerboard"] = "checkerboard"
    color1: Color = "#141827"
    color2: Color = "#F5F4EC"
    palette = ("color1", "color2")
    limits = bounds(GENERATOR_CONTROLS["checkerboard"])


@dataclass(frozen=True)
class NoiseSample:
    """Store a sampled value-noise field using pixels for scale and translation."""

    seed: int
    octaves: int
    persistence: float
    scale_px: float
    x_px: float
    y_px: float
    evolution: float
    contrast: float
    brightness: float
    turbulent: bool = False


class FractalNoise(Bounded):
    """Generate grayscale value noise with independently animated spatial and temporal controls."""

    kind: Literal["fractal_noise", "turbulent_noise"] = "fractal_noise"
    seed: int = Field(default=0, strict=True, ge=0, le=4294967295)
    octaves: int = Field(default=5, strict=True, ge=1, le=8)
    persistence: float = Field(default=0.5, strict=True, ge=0, le=1)
    scale: Animated = 0.25
    offset_x: Animated = 0.0
    offset_y: Animated = 0.0
    evolution: Animated = 0.0
    contrast: Animated = 1.0
    brightness: Animated = 0.0
    limits = {
        "scale": (0.005, 8.0),
        "offset_x": (-1000, 1000),
        "offset_y": (-1000, 1000),
        "evolution": (-10000, 10000),
        "contrast": (0, 32),
        "brightness": (-1, 1),
    }

    def sample(self, progress: float, *, width: int, height: int) -> NoiseSample:
        """Sample curves without advancing a random number generator."""
        check_canvas(width, height)
        return NoiseSample(
            self.seed,
            self.octaves,
            self.persistence,
            self.at("scale", progress) * min(width, height),
            self.at("offset_x", progress) * width,
            self.at("offset_y", progress) * height,
            self.at("evolution", progress),
            self.at("contrast", progress),
            self.at("brightness", progress),
            self.kind == "turbulent_noise",
        )


class TurbulentNoise(FractalNoise):
    """Default a procedural reveal to absolute signed lattice noise."""

    kind: Literal["turbulent_noise"] = "turbulent_noise"
