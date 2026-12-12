"""Describe seeded grain on limited-range SDR video."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FilmGrain(BaseModel):
    """Set grain strength and size, with separate luma gains at black and white."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    intensity: float = Field(default=0.25, ge=0, le=1)
    size: Literal[1, 2, 3] = 1
    monochrome: bool = True
    shadows: float = Field(default=1, ge=0, le=1)
    highlights: float = Field(default=0.45, ge=0, le=1)
    seed: int = Field(default=43, ge=0, le=2147483647, strict=True)
