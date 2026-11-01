"""Response models for edit planning."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MusicPacingPart(BaseModel):
    """One desired beat stride ending on the original music clock."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    end: float
    beat_stride: int = Field(ge=1, le=32, strict=True)
    energy: Literal["low", "rising", "high"]
    reason: str = Field(min_length=1)


class MusicPacingPlan(BaseModel):
    """Ordered cut-density intentions covering the selected music window."""

    model_config = ConfigDict(extra="forbid")
    parts: list[MusicPacingPart] = Field(min_length=1, max_length=32)
