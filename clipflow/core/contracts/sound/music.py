"""Analyzed music and the settings of the analysis."""

from dataclasses import dataclass
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BeatPoint(BaseModel):
    """Single musical beat or onset.

    :ivar time: Timestamp in seconds.
    :ivar strength: Normalized strength (0.0 to 1.0).
    :ivar is_downbeat: True if first beat of measure.
    :ivar accent_score: Continuous multi-feature accent strength (0.0 to 1.0).
    """

    time: float = Field(..., ge=0.0, description="Timestamp of the beat in seconds from start of song")
    strength: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Normalized strength of the beat/onset (0.0 to 1.0)"
    )
    is_downbeat: bool = Field(
        default=False, description="True if this beat marks the first beat of a measure (downbeat)"
    )
    accent_score: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Multi-feature continuous accent score (0.0 to 1.0)"
    )


class MusicAnalysis(BaseModel):
    """Music track analysis result.

    :ivar file_path: Path to music track.
    :ivar duration: Duration in seconds.
    :ivar bpm: Detected tempo in BPM.
    :ivar beats: List of detected BeatPoints.
    :ivar onsets: Detected transient accents for aggressive cuts.
    :ivar best_start: Start of best 15-30s section.
    :ivar best_end: End of best 15-30s section.
    """

    file_path: str = Field(..., description="File path to the analyzed music track")
    duration: float = Field(..., gt=0.0, description="Total song duration in seconds")
    bpm: float = Field(..., gt=0.0, description="Detected Beats Per Minute (tempo)")
    beats: List[BeatPoint] = Field(
        default_factory=list, description="Chronological list of detected musical beat points"
    )
    onsets: List[BeatPoint] = Field(
        default_factory=list, description="Chronological transient accents for adaptive cut density"
    )
    # Window bounds share the track clock; the caller chooses the requested length.
    best_start: float = Field(
        default=0.0, ge=0.0, description="Start timestamp of the most edit-worthy 15-30s section"
    )
    best_end: float = Field(..., gt=0.0, description="End timestamp of the most edit-worthy section")

    @model_validator(mode="after")
    def validate_best_interval(self) -> "MusicAnalysis":
        """Require increasing bounds on the original music-file time axis.

        Raises:
            ValueError: If the selected window has no positive duration.
        """
        if self.best_end <= self.best_start:
            raise ValueError(
                f"best_end ({self.best_end}s) must be greater than best_start ({self.best_start}s)"
            )
        return self


PROMPT_VERSION = "music-character-v1"
PREPROCESSING = "ffmpeg-pcm-s16le-mono-16000-v1"
FALLBACK_BPM = 120.0
ONSET_ACCENT_WEIGHT = 0.6
BASS_ACCENT_WEIGHT = 0.4
DOWNBEAT_ACCENT_THRESHOLD = 0.80
DEFAULT_WINDOW_SECONDS = 20.0
DEFAULT_SAMPLE_RATE = 22050
ANALYSIS_HOP_LENGTH = 512
BASS_MIN_HZ = 20
BASS_MAX_HZ = 150
BASS_MEL_BANDS = 8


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
