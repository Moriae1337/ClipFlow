"""Visual evidence values, refinement decisions and motion representations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from clipflow.contracts.media import SceneCard as SceneCard


@dataclass
class RefinementStats:
    """Local refinement outcomes, separate from timeline and source selection."""

    inspected_scenes: int = 0
    edge_cleanups: int = 0
    shifted_clips: int = 0
    replacements: int = 0
    inspection_errors: int = 0
    unresolved_cuts: int = 0


@dataclass
class RefinementDecision:
    """Transient source-range evidence for one selected timeline occurrence."""

    clip_index: int
    original_index: int
    chosen_index: int
    before_range: tuple[float, float]
    after_range: tuple[float, float]
    outcome: str = "interrupted"
    reason: str = "inspection_interrupted"


@dataclass(frozen=True)
class WindowMotionProfile:
    """Motion evidence aligned by sample index.

    :ivar times: Increasing video-relative timestamps in seconds.
    :ivar histograms: Directional flow bins per sample, weighted in pixels per second.
    :ivar activity: Mean flow magnitude in pixels per second per sample.
    :ivar sharpness: Laplacian variance per sample.
    """

    times: np.ndarray
    histograms: np.ndarray
    activity: np.ndarray
    sharpness: np.ndarray


# Compatibility alias for local window motion
MotionProfile = WindowMotionProfile


class SceneDescription(BaseModel):
    """Observations about sampled frames, rather than an inferred full story."""

    model_config = ConfigDict(extra="forbid")
    scene_id: int = Field(ge=0)
    subject: str = Field(min_length=1, max_length=240)
    action: str = Field(min_length=1, max_length=320)
    final_visible_state: str = Field(min_length=1, max_length=240)
    action_completion: Literal["visible", "not_visible", "uncertain"]
    uncertainty: str = Field(max_length=320)


class SceneDescriptionBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    descriptions: list[SceneDescription]


class SearchDecision(BaseModel):
    """One evidence-based decision for an exact query and supplied scene."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query_index: int = Field(ge=0, strict=True)
    scene_id: int = Field(ge=0, strict=True)
    # Live 56da87ff: reasons echoed the query; describing first makes the verdict follow the images.
    seen: str = Field(min_length=1, max_length=300)
    verdict: Literal["confirmed", "rejected", "uncertain"]
    reason: str = Field(min_length=1, max_length=600)
    # Transcript timing cannot tell on-screen speech from an off-screen voice (one source: ~70% of
    # speech-timed shots showed no mouth); the image check can.
    talking_mouth: Literal["yes", "no", "unclear"] = "unclear"
    # Live 9d45: the subject showed only at the shot's end, but trims start at its first frame.
    visible: Literal["start", "middle", "end", "throughout"] = "throughout"


class SearchVerification(BaseModel):
    """Complete query-scene decisions, including rejected and ambiguous candidates."""

    model_config = ConfigDict(extra="forbid")
    decisions: list[SearchDecision] = Field(max_length=240)
