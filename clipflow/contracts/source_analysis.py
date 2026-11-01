"""Prepared source evidence independent of decoding, storage and edit planning."""

from dataclasses import dataclass
from typing import List, Tuple

from clipflow.contracts.media import CandidateSegment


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


# Backward compatibility alias
MotionProfile = SourceMotionProfile


@dataclass(frozen=True)
class SourceAnalysis:
    """Candidates and aligned motion profiles on the original source-video clock."""

    candidates: List[CandidateSegment]
    motion_profiles: List[SourceMotionProfile]
    complete: bool


__all__ = [
    "MotionSample",
    "SourceMotionProfile",
    "MotionProfile",
    "SourceAnalysis",
]
