"""Time individual stack operations on a shared output frame clock."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from clipflow.contracts.effect_sampling import Animated
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.layer_effects import Opacity
from clipflow.contracts.mask import Mask


class OperationWindow(BaseModel):
    """Limit one operation to [start, end) and mix its result within an optional mask."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    index: StrictInt = Field(ge=0)
    start: StrictInt = Field(default=0, ge=0)
    end: Optional[StrictInt] = Field(default=None, gt=0)
    enabled: StrictBool = True
    mix: Animated = 1.0
    mask: Optional[Mask] = None

    @model_validator(mode="after")
    def validate_window(self) -> "OperationWindow":
        if self.end is not None and self.end <= self.start:
            raise ValueError("Empty operation interval.")
        Opacity(value=self.mix)
        return self

    def active(self, frame: int, frames: int) -> bool:
        return self.enabled and self.start <= frame < (self.end or frames)


class WindowedStack(EffectStack):
    """Give selected operations independent clocks inside one shutter group."""

    windows: tuple[OperationWindow, ...]

    @model_validator(mode="after")
    def validate_windows(self) -> "WindowedStack":
        seen = set()
        for w in self.windows:
            if w.index >= len(self.effects) or w.index in seen:
                raise ValueError("Window indices must be unique and point to existing operations.")
            seen.add(w.index)
        return self
