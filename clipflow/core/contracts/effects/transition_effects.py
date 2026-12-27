"""Describe wipes and surface transformations on the same transition clock."""

from typing import Annotated, Literal, Optional, Union

from pydantic import Field, StrictBool, field_validator, model_validator

from clipflow.core.contracts.effects.effect_sampling import (
    Animated,
    Bounded,
    Control,
    bounds,
    center,
    check,
    strength,
)
from clipflow.core.contracts.effects.generators import TurbulentNoise
from clipflow.core.contracts.scalar_curve import ScalarCurve

WIPE_CONTROLS = {
    "feather": Control(0.02, 0, 1, "fraction of reveal field"),
    "angle_deg": Control(0, -36000, 36000, "clockwise degrees"),
    "center_x": center,
    "center_y": center,
    "phase": Control(0, -10000, 10000, "cycles"),
    "spacing": Control(0.1, 0.001, 4, "fraction of short side"),
    "aspect": Control(1, 0.05, 20, "width / height"),
}


class TransitionProgress(Bounded):
    completion: Optional[ScalarCurve] = None

    @field_validator("completion")
    @classmethod
    def check_completion(cls, value):
        if value is not None:
            if value.keys[0].value != 0 or value.keys[-1].value != 1:
                raise ValueError("Completion must run from zero to one.")
            for key in value.keys:
                check("completion", key.value, strength)
        return value

    def progress(self, t: float) -> float:
        """Sample completion on a clock spanning the first and last visible frames."""
        return check("completion", self.completion.value_at(t) if self.completion else t, strength)


class _Reveal(TransitionProgress):
    feather: Animated = 0.02
    reverse: StrictBool = False

    limits = bounds(WIPE_CONTROLS)


class LinearWipe(_Reveal):
    kind: Literal["linear_wipe"] = "linear_wipe"
    angle_deg: Animated = 0.0


class _Centered(_Reveal):
    center_x: Animated = 0.5
    center_y: Animated = 0.5


class RadialWipe(_Centered):
    kind: Literal["radial_wipe"] = "radial_wipe"
    angle_deg: Animated = 0.0


class VenetianBlinds(_Reveal):
    kind: Literal["venetian_blinds"] = "venetian_blinds"
    angle_deg: Animated = 0.0
    spacing: Animated = 0.1
    phase: Animated = 0.0


class IrisWipe(_Centered):
    kind: Literal["iris_wipe"] = "iris_wipe"
    shape: Literal["ellipse", "rectangle"] = "ellipse"
    aspect: Animated = 1.0


class BlockDissolve(_Reveal):
    kind: Literal["block_dissolve"] = "block_dissolve"
    columns: int = Field(default=24, ge=1, le=512, strict=True)
    rows: int = Field(default=14, ge=1, le=512, strict=True)
    seed: int = Field(default=0, ge=0, le=4294967295, strict=True)


class TurbulentReveal(_Reveal):
    kind: Literal["turbulent_noise"] = "turbulent_noise"
    noise: TurbulentNoise = Field(default_factory=TurbulentNoise)


class GradientWipe(_Reveal):
    """Reveal by a four-corner luminance ramp or the incoming image."""

    kind: Literal["gradient_wipe"] = "gradient_wipe"
    source: Literal["ramp", "incoming"] = "ramp"
    corners: tuple[float, float, float, float] = (0, 1, 1, 0)

    @field_validator("corners")
    @classmethod
    def validate_stops(cls, values):
        if any(not 0 <= v <= 1 for v in values):
            raise ValueError("Expected four normalized gradient values.")
        return values


class VenetianGrid(VenetianBlinds):
    """Open rectangular cells on two perpendicular axes."""

    kind: Literal["venetian_grid"] = "venetian_grid"  # type: ignore[assignment]  # Its own name, the same settings.


WIPE_TYPES = (
    LinearWipe, RadialWipe, VenetianBlinds, IrisWipe, BlockDissolve, TurbulentReveal,
    GradientWipe, VenetianGrid,
)
Wipe = Annotated[
    Union[LinearWipe, RadialWipe, VenetianBlinds, IrisWipe, BlockDissolve, TurbulentReveal,
          GradientWipe, VenetianGrid],
    Field(discriminator="kind"),
]


SURFACE_CONTROLS = {
    "size": Control(0.09, 0, 1, "fraction of short side"),
    "perspective": Control(0.45, 0, 1, "inverse camera distance in face widths"),
    "shade": Control(0.55, 0, 1),
    "curl": Control(0.13, 0.005, 0.45, "fraction of travel axis"),
    "tilt": Control(0.22, -0.9, 0.9, "fraction of travel axis"),
}


class _Surface(TransitionProgress):
    limits = bounds(SURFACE_CONTROLS)


class MosaicTransition(_Surface):
    """Coarsen both pictures around a central dissolve."""

    kind: Literal["mosaic_transition"] = "mosaic_transition"
    size: Animated = 0.09


class _Turn(_Surface):
    axis: Literal["x", "y"] = "x"
    reverse: StrictBool = False
    shade: Animated = 0.55


class _PlaneTurn(_Turn):
    perspective: Animated = 0.45


class CardFlip(_PlaneTurn):
    """Show opposite pictures on the two sides of one turning plane."""

    kind: Literal["card_flip"] = "card_flip"


class PageTurn(_Turn):
    """Curl the outgoing image back across a tilted boundary."""

    kind: Literal["page_turn"] = "page_turn"
    curl: Animated = 0.13
    tilt: Animated = 0.22


class CubeRotation(_PlaneTurn):
    """Rotate adjacent textured faces sharing a projected edge."""

    kind: Literal["cube_rotation"] = "cube_rotation"


SlideMode = Literal["push", "cover", "reveal", "split_open", "split_close", "strips"]


class Slide(_Surface):
    """Translate prepared layers along one canvas axis in whole pixels."""

    kind: Literal["slide"] = "slide"
    mode: SlideMode = "push"
    axis: Literal["x", "y"] = "x"
    reverse: StrictBool = False
    strips: Optional[int] = Field(default=None, strict=True, ge=2, le=128)

    @model_validator(mode="after")
    def validate_strips(self) -> "Slide":
        if self.strips is not None and self.mode != "strips":
            raise ValueError("Only strips mode accepts a strip count.")
        return self


SURFACE_TYPES = (MosaicTransition, CardFlip, PageTurn, CubeRotation, Slide)
Surface = Annotated[Union[MosaicTransition, CardFlip, PageTurn, CubeRotation, Slide], Field(discriminator="kind")]
