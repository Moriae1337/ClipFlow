"""Media assets, candidate segments and per-source motion evidence."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field, model_validator

# Listening requests can span several short playback copies on the same file clock.
MAX_REVIEW_WINDOWS = 3
LISTEN_SECONDS = 15
EXCERPT_SECONDS = 5
MEASURE_SECONDS = 30
MAX_MEASURE_MARKS = 64


class CandidateSegment(BaseModel):
    """Sub-clip candidate segment extracted from raw media."""

    # Source bounds and peak_motion_time share the original video's clock.
    asset_id: str = Field(..., description="ID of the source video this segment is extracted from")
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

        Raises:
            ValueError: If the source end is not later than its start.
        """
        if self.source_end <= self.source_start:
            raise ValueError(
                f"source_end ({self.source_end}s) must be greater than source_start ({self.source_start}s)"
            )
        return self


WINDOW_ANALYSIS_ALGORITHM = "source-window-v1"


@dataclass(frozen=True)
class MotionSample:
    """One normalized flow observation at a source-video timestamp in seconds."""

    time: float
    score: float


@dataclass(frozen=True)
class SourceMotionProfile:
    """Observed flow samples, not semantic impacts or a continuous motion signal."""

    source_start: float
    source_end: float
    fps: float
    samples: Tuple[MotionSample, ...]
    complete: bool
    method: str = "farneback-160x120-step4-v1"


@dataclass(frozen=True)
class SourceAnalysis:
    """Candidates and aligned motion profiles on the original source-video clock."""

    candidates: List[CandidateSegment]
    motion_profiles: List[SourceMotionProfile]
    complete: bool
