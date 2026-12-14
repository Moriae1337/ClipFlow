"""Describe editable spatial fills without binding to a media backend."""

from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, check_progress, resolve
from clipflow.contracts.light_controls import Control, check
from clipflow.contracts.scalar_curve import ScalarCurve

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
    kind: str
    params: dict[str, float]
    colors: tuple[str, ...]
    radial: bool


class _Generator(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    palette: ClassVar[tuple[str, ...]]

    @field_validator("*")
    @classmethod
    def validate_controls(cls, value, info):
        kind = cls.model_fields["kind"].default
        spec = GENERATOR_CONTROLS[kind].get(info.field_name)
        if spec:
            values = (k.value for k in value.keys) if isinstance(value, ScalarCurve) else (value,)
            for number in values:
                check(info.field_name, number, spec)
        return value

    def sample(self, progress: float, *, width: int, height: int) -> GeneratorSample:
        """Resolve scalar curves and preserve normalized coordinates for rasterization."""
        check_canvas(width, height)
        check_progress(progress)
        params = {
            name: check(name, resolve(getattr(self, name), progress), spec)
            for name, spec in GENERATOR_CONTROLS[self.kind].items()
        }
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


class CheckerboardEffect(_Cells):
    """Alternate two colors around an animated grid intersection."""

    kind: Literal["checkerboard"] = "checkerboard"
    color1: Color = "#141827"
    color2: Color = "#F5F4EC"
    palette = ("color1", "color2")
