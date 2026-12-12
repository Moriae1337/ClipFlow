"""Ordered audio processing controls shared by mix plans and editors."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LowPass(BaseModel):
    """Attenuate frequencies above the cutoff and blend with the input."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["lowpass"] = "lowpass"
    enabled: bool = True
    cutoff_hz: float = Field(gt=0, lt=24000)
    mix: float = Field(default=1, ge=0, le=1)
