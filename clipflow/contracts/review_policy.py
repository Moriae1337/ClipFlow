"""Advisory thresholds for decoded picture review."""

from pydantic import BaseModel, ConfigDict, Field


class ReviewPolicy(BaseModel):
    """Use 8-bit luma units for image differences and seconds for durations."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)
    black_luma: float = Field(default=4.0, ge=0, le=255)
    black_frames: int = Field(default=2, ge=1)
    still_mae: float = Field(default=0.3, ge=0, le=255)
    still_seconds: float = Field(default=0.5, gt=0, le=3600)
    match_mae: float = Field(default=6.0, ge=0, le=255)
    match_margin: float = Field(default=1.0, ge=0, le=255)
