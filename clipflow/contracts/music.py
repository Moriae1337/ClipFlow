"""
Music analysis schemas.
"""

from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class BeatPoint(BaseModel):
    """
    Single musical beat or onset.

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


class MusicSection(BaseModel):
    """
    Macro acoustic section of the track (e.g. intro, buildup, drop, action, cooldown).
    """

    start: float = Field(..., ge=0.0, description="Start timestamp of the section in seconds")
    end: float = Field(..., gt=0.0, description="End timestamp of the section in seconds")
    label: str = Field(..., description="Section label: intro, buildup, drop, action, cooldown")
    energy_level: str = Field(default="medium", description="Energy category: low, rising, high, peak")
    mean_energy: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Normalized average RMS/onset energy (0.0 to 1.0)"
    )


class MusicProfile(BaseModel):
    """
    High-level summary of the track's structure and dynamics for planning and VLM prompt context.
    """

    bpm: float = Field(..., gt=0.0, description="Detected tempo in BPM")
    drop_time: Optional[float] = Field(
        default=None, description="Timestamp of detected major drop/climax in seconds"
    )
    energy_arc: str = Field(
        default="buildup_drop", description="Description of dynamic arc (e.g. buildup_drop, steady_action)"
    )
    sections: List[MusicSection] = Field(default_factory=list, description="Macro structural sections")


class MusicAnalysis(BaseModel):
    """
    Music track analysis result.

    :ivar file_path: Path to music track.
    :ivar duration: Duration in seconds.
    :ivar bpm: Detected tempo in BPM.
    :ivar beats: List of detected BeatPoints.
    :ivar onsets: Detected transient accents for aggressive cuts.
    :ivar best_start: Start of best 15-30s section.
    :ivar best_end: End of best 15-30s section.
    :ivar sections: Detected macro musical sections within the track.
    :ivar profile: High-level music profile for narrative planning.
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
    sections: List[MusicSection] = Field(
        default_factory=list, description="Macro acoustic sections in the selected window"
    )
    profile: Optional[MusicProfile] = Field(
        default=None, description="High-level music profile for editorial planning"
    )

    @property
    def best_duration(self) -> float:
        """Return the selected music-window length in seconds."""
        return self.best_end - self.best_start

    @model_validator(mode="after")
    def validate_best_interval(self) -> "MusicAnalysis":
        """Require increasing bounds on the original music-file time axis.

        :raises ValueError: If the selected window has no positive duration.
        """
        if self.best_end <= self.best_start:
            raise ValueError(
                f"best_end ({self.best_end}s) must be greater than best_start ({self.best_start}s)"
            )
        return self
