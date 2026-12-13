"""Describe a visual layer independently of its composition and renderer."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.layer_effects import Opacity


class LayerMask(BaseModel):
    """Reference a project mask by name, following its active version unless pinned."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mask_id: str = Field(min_length=1, pattern=r"\S")
    version: Optional[StrictInt] = Field(default=None, ge=1)
    invert: StrictBool = False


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
    enabled: StrictBool = True
    opacity: Opacity = Opacity()
    effects: EffectStack = EffectStack()
    mask: Optional[LayerMask] = None

    def is_active(self, frame: int) -> bool:
        """Check membership in the enabled layer's half-open output interval."""
        return self.enabled and self.start_frame <= frame < self.start_frame + self.duration_frames
