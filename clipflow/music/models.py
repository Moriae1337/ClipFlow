"""Internal music evidence and pacing values independent of decoding and provider SDKs."""

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.contracts.music import BeatPoint, MusicAnalysis
from clipflow.music.constants import (
    PREPROCESSING,
    PROMPT_VERSION,
    TIMING_EPSILON,
)
from clipflow.music.prompts import SYSTEM_PROMPT


@dataclass(frozen=True)
class ActivitySample:
    """Acoustic measurements between original-music timestamps in seconds."""

    start: float
    end: float
    energy_db: float
    bass_db: float
    onset_strength: float
    onset_count: int


@dataclass(frozen=True)
class MusicActivity:
    """Beat-aligned evidence with explicit limitations, not calibrated confidence."""

    samples: tuple[ActivitySample, ...]
    reliable: bool
    reason: str
    unreliable_ranges: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class PreparedMusic:
    """Existing music analysis and additional acoustic evidence from one decode."""

    music: MusicAnalysis
    activity: MusicActivity


@dataclass(frozen=True)
class PacingSpan:
    """A proposed stride on the original music clock, before cut selection."""

    start: float
    end: float
    state: str
    beat_stride: int
    activity_score: float
    reason: str


class MusicPassage(BaseModel):
    """Approximate audible passage on the original music clock, in seconds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    character: str
    uncertainty: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def ordered(self) -> "MusicPassage":
        """Require a positive source interval."""
        if self.end <= self.start:
            raise ValueError("Passage end must follow start")
        return self


class RecognizableLyric(MusicPassage):
    """Optional approximate vocal evidence, never a forced transcription."""

    character: str = "vocal"
    # Preserve the existing lyric JSON schema, which intentionally overrides the passage field.
    uncertainty: str = ""  # type: ignore[assignment]
    text: Optional[str] = None
    intelligibility: Literal["recognizable", "partial", "unintelligible"]

    @model_validator(mode="after")
    def intelligible(self) -> "RecognizableLyric":
        """Keep unknown words explicit."""
        if self.intelligibility == "unintelligible" and self.text is not None:
            raise ValueError("Unintelligible lyrics cannot contain inferred words")
        if self.intelligibility != "unintelligible" and not self.text:
            raise ValueError("Recognizable lyrics require words")
        return self


class MusicDescription(BaseModel):
    """Audible descriptive evidence without authority over beat timing."""

    model_config = ConfigDict(extra="forbid")
    character: str
    passages: list[MusicPassage] = Field(default_factory=list)
    uncertainty: list[str] = Field(default_factory=list)
    lyrics: list[RecognizableLyric] = Field(default_factory=list)


class MusicInterpretationProvenance(BaseModel):
    """Audio identity and observed provider cost for one interpretation."""

    source: Literal["audio_model", "user_brief", "unknown"] = "unknown"
    provider: str = "none"
    model: str = ""
    content_sha256: str = ""
    audio_sha256: str = ""
    identity: str = ""
    requested_start: float
    requested_end: float
    excerpt_start: float
    excerpt_end: float
    preprocessing: str = PREPROCESSING
    prompt_version: str = PROMPT_VERSION
    cache_hit: bool = False
    usage: dict[str, int] = Field(default_factory=dict)
    latency_seconds: float = 0
    failure: Optional[str] = None


class MusicInterpretation(MusicDescription):
    """Versioned music evidence with explicit unknown and user-described modes."""

    version: Literal["music-interpretation-v1"] = "music-interpretation-v1"
    status: Literal["observed", "unknown", "user_description"]
    provenance: MusicInterpretationProvenance


@dataclass(frozen=True)
class AudioInterpretationRequest:
    """One prepared audio request with timestamps in original-source seconds."""

    model: str
    audio_bytes: bytes
    excerpt_start: float
    excerpt_end: float
    system_prompt: str = SYSTEM_PROMPT
    response_schema: Any = MusicDescription


@dataclass
class AudioInterpretationResponse:
    """Raw structured provider reply and available usage counters."""

    payload: Any
    usage: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class CutGrid:
    """Validated musical cut points and model-supplied pacing intervals."""

    points: tuple[BeatPoint, ...]
    min_cut_duration: float
    min_final_duration: float
    pacing_spans: tuple[PacingSpan, ...] = ()

    def __post_init__(self) -> None:
        if len(self.points) < 2:
            raise ValueError("CutGrid needs a start and an end point.")
        durations = [right.time - left.time for left, right in zip(self.points, self.points[1:])]
        if any(duration + TIMING_EPSILON < self.min_cut_duration for duration in durations):
            raise ValueError("CutGrid contains a shot shorter than its minimum duration.")
        if durations[-1] + TIMING_EPSILON < self.min_final_duration:
            raise ValueError("CutGrid contains a final shot shorter than its reserve.")
