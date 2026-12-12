"""Describe a static vignette in normalized frame coordinates."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Vignette(BaseModel):
    """Keep a clear center and smoothly darken the outer part of the picture."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    center_x: float = Field(default=0.5, ge=0, le=1)
    center_y: float = Field(default=0.5, ge=0, le=1)
    shape: Literal["ellipse", "circle"] = "ellipse"
    radius: float = Field(default=0.45, ge=0, le=2)
    feather: float = Field(default=0.8, gt=0, le=2)
    intensity: float = Field(default=0.45, ge=0, le=1)
