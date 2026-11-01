"""
Media asset and candidate segment schemas.
"""

from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class MediaAsset(BaseModel):
    """
    Metadata for an imported raw media file.
    """

    id: str = Field(..., description="Unique identifier for the media asset")
    file_path: str = Field(..., description="Absolute or relative file system path to the media file")
    duration: float = Field(..., gt=0.0, description="Total duration of the media file in seconds")
    fps: float = Field(..., gt=0.0, description="Frames per second (e.g. 23.976, 29.97, 60.0)")
    width: int = Field(..., gt=0, description="Width of video in pixels (e.g. 1920)")
    height: int = Field(..., gt=0, description="Height of video in pixels (e.g. 1080)")
    has_audio: bool = Field(default=False, description="True if the raw video file contains an audio track")


class CandidateSegment(BaseModel):
    """
    Sub-clip candidate segment extracted from raw media.
    """

    # Source bounds and peak_motion_time share the original video's clock.
    asset_id: str = Field(..., description="ID of the parent MediaAsset this segment is extracted from")
    file_path: str = Field(..., description="Path to the parent media file")
    source_start: float = Field(
        ..., ge=0.0, description="Start timestamp within the raw media file in seconds"
    )
    source_end: float = Field(..., gt=0.0, description="End timestamp within the raw media file in seconds")
    motion_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Normalized motion intensity score (0.0=static, 1.0=high motion)",
    )
    quality_score: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Visual quality score (sharpness/exposure/clarity)"
    )
    peak_motion_time: Optional[float] = Field(
        default=None, description="Timestamp of the highest motion impact frame inside candidate segment"
    )

    @property
    def duration(self) -> float:
        """Return candidate duration in seconds on its original-video time axis."""
        return self.source_end - self.source_start

    @model_validator(mode="after")
    def validate_timestamps(self) -> "CandidateSegment":
        """Require an increasing original-video interval.

        :raises ValueError: If the source end is not later than its start.
        """
        if self.source_end <= self.source_start:
            raise ValueError(
                f"source_end ({self.source_end}s) must be greater than source_start ({self.source_start}s)"
            )
        return self


@dataclass(frozen=True)
class SceneCard:
    """Compact visual summary of one candidate segment."""

    candidate_index: int
    image_bytes: bytes
    mime_type: str
