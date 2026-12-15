"""Describe a visual layer independently of its composition and renderer."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_serializer, model_validator

from clipflow.contracts.compositing import BlendMode, LayerMatte, Strength
from clipflow.contracts.despill import Despill
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.grade import validate_curves
from clipflow.contracts.layer_effects import Opacity
from clipflow.contracts.layer_mask import LayerMask as LayerMask


class LayerGrade(BaseModel):
    """Correct exposure in stops, contrast and saturation before adjustment effects."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    exposure: float = Field(default=0, ge=-3, le=3)
    contrast: float = Field(default=1, ge=0, le=2)
    saturation: float = Field(default=1, ge=0, le=2)
    curves: dict[str, list[list[float]]] | None = None

    @model_validator(mode="after")
    def check_grade(self) -> "LayerGrade":
        validate_curves(self.curves or {})
        if not self.curves and (self.exposure, self.contrast, self.saturation) == (0, 1, 1):
            raise ValueError("Supply a correction or use clear_grade to remove it.")
        return self


class VisualLayer(BaseModel):
    """Place a visual source on the composition's output frame grid.

    :ivar start_frame: First included zero-based output frame.
    :ivar source_start_seconds: In-point in the original source, in seconds.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    id: str = Field(min_length=1, pattern=r"\S")
    source_id: str = Field(min_length=1, pattern=r"\S")
    start_frame: StrictInt = Field(default=0, ge=0)
    duration_frames: StrictInt = Field(gt=0)
    source_start_seconds: float = Field(default=0.0, strict=True, ge=0)
    source_end_seconds: float | None = Field(default=None, gt=0, strict=True)
    speed: float = Field(default=1.0, gt=0, strict=True)
    loop: StrictBool = False
    reverse: StrictBool = False
    children: tuple["VisualLayer", ...] = ()
    adjustment: StrictBool = False
    grade: LayerGrade | None = None
    enabled: StrictBool = True
    opacity: Opacity = Opacity()
    effects: EffectStack = EffectStack()
    mask: Optional[LayerMask] = None
    include_mask: Optional[LayerMask] = None
    exclude_mask: Optional[LayerMask] = None
    mask_space: Literal["canvas", "layer"] = "canvas"
    despill: Optional[Despill] = None
    blend_mode: BlendMode = "normal"
    blend_strength: Strength = 1.0
    track_matte: Optional[LayerMatte] = None
    matte_only: StrictBool = False

    @model_validator(mode="after")
    def check_source_interval(self) -> "VisualLayer":
        if self.source_end_seconds is not None and self.source_end_seconds <= self.source_start_seconds:
            raise ValueError("Source end must follow source start")
        return self

    @model_validator(mode="after")
    def check_blend(self) -> "VisualLayer":
        if self.grade is not None and not self.adjustment:
            raise ValueError("Color grades require an adjustment layer.")
        if self.children or self.adjustment:
            if (
                self.source_start_seconds
                or self.source_end_seconds is not None
                or self.speed != 1
                or self.loop
                or self.reverse
            ):
                raise ValueError("Virtual layers cannot retime a file.")
            refs = (
                self.mask,
                self.include_mask,
                self.exclude_mask,
                self.despill.protection_mask if self.despill else None,
            )
            if any(r and r.time_space == "source" for r in refs):
                raise ValueError("Virtual layers have no source mask clock.")
        if self.adjustment and (
            self.children
            or self.matte_only
            or self.mask_space != "canvas"
            or self.blend_mode != "normal"
            or self.despill
        ):
            raise ValueError("Adjustments use canvas masks, normal mixing and an effect stack.")
        if self.blend_mode == "normal" and self.blend_strength != 1:
            raise ValueError("Blend strength requires a non-normal mode.")
        return self

    @model_serializer(mode="wrap")
    def serialize_layer(self, handler):
        """Preserve the original layer JSON when compositing controls are unused."""
        data = handler(self)
        for key in (
            "source_end_seconds",
            "speed",
            "loop",
            "reverse",
            "blend_mode",
            "blend_strength",
            "track_matte",
            "matte_only",
            "despill",
            "include_mask",
            "exclude_mask",
            "mask_space",
            "children",
            "adjustment",
            "grade",
        ):
            if getattr(self, key) == type(self).model_fields[key].default:
                data.pop(key, None)
        return data

    def is_active(self, frame: int) -> bool:
        """Check membership in the enabled layer's half-open output interval."""
        return self.enabled and self.start_frame <= frame < self.start_frame + self.duration_frames
