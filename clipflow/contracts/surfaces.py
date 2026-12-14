"""Describe pairwise transformations of prepared transition layers."""

from typing import Annotated, Literal, Optional, Union

from pydantic import Field, StrictBool, field_validator, model_validator

from clipflow.contracts.effect_sampling import Animated, resolve
from clipflow.contracts.light_controls import Control, check
from clipflow.contracts.scalar_curve import ScalarCurve
from clipflow.contracts.wipes import TransitionProgress

SURFACE_CONTROLS = {
    "size": Control(0.09, 0, 1, "fraction of short side"),
    "perspective": Control(0.45, 0, 1, "inverse camera distance in face widths"),
    "shade": Control(0.55, 0, 1),
    "curl": Control(0.13, 0.005, 0.45, "fraction of travel axis"),
    "tilt": Control(0.22, -0.9, 0.9, "fraction of travel axis"),
}


class _Surface(TransitionProgress):
    @field_validator("*")
    @classmethod
    def check_controls(cls, value, info):
        spec = SURFACE_CONTROLS.get(info.field_name)
        if spec:
            keys = (k.value for k in value.keys) if isinstance(value, ScalarCurve) else (value,)
            for number in keys:
                check(info.field_name, number, spec)
        return value

    def at(self, name: str, t: float) -> float:
        return check(name, resolve(getattr(self, name), t), SURFACE_CONTROLS[name])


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
