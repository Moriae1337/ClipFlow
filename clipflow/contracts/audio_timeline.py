"""Editor-independent stereo audio events and automation."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from clipflow.contracts.audio_effects import AudioEffect


class _AudioModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class GainPoint(_AudioModel):
    """A gain in dB at a local playback time in seconds."""

    at: float = Field(ge=0)
    db: float = Field(ge=-120, le=36)


class GainStage(_AudioModel):
    """Static trim plus a linear-in-decibels gain envelope."""

    gain_db: float = Field(default=0, ge=-120, le=36)
    envelope: list[GainPoint] = Field(default_factory=list)

    @field_validator("envelope")
    @classmethod
    def ordered(cls, points):
        if any(a.at >= b.at for a, b in zip(points, points[1:])):
            raise ValueError("Gain times must be strictly increasing.")
        return points


class AudioEvent(GainStage):
    """Source offset and length in seconds, placed on the preview clock."""

    path: str = Field(min_length=1)
    at: float
    offset: float = Field(default=0, ge=0)
    duration: float = Field(gt=0)
    stem: Optional[str] = None
    stem_offset: Optional[float] = Field(default=None, ge=0)
    blend: float = Field(default=0, ge=0, le=1)
    rate: float = Field(default=1, ge=0.125, le=8)
    reverse: bool = False
    anchor: Literal["start", "peak", "energy"] = "start"
    fade_in: float = Field(default=0, ge=0)
    fade_out: float = Field(default=0, ge=0)
    pan: float = Field(default=0, ge=-1, le=1)
    duck_db: float = Field(default=0, ge=-60, le=0)
    duck_ramp: float = Field(default=0.08, ge=0)
    normalize: Optional[Literal["peak", "rms"]] = None
    level_db: float = Field(default=-18, ge=-100, le=0)
    highpass: Optional[float] = Field(default=None, gt=0, lt=24000)
    lowpass: Optional[float] = Field(default=None, gt=0, lt=24000)

    @model_validator(mode="after")
    def valid_event(self):
        if (self.blend or self.stem_offset is not None) and not self.stem:
            raise ValueError("Supply a stem for isolation.")
        if self.lowpass and self.highpass and self.highpass >= self.lowpass:
            raise ValueError("Empty filter pass band.")
        return self


class AudioTrack(GainStage):
    """Events share a bus gain, mute state and role."""

    name: str = Field(min_length=1)
    role: Literal["music", "voice", "scene", "sfx", "ambience"]
    muted: bool = False
    events: list[AudioEvent] = Field(min_length=1)
    effects: list[AudioEffect] = Field(default_factory=list)

    @field_validator("effects")
    @classmethod
    def unique_effect_ids(cls, effects: list[AudioEffect]) -> list[AudioEffect]:
        if len({effect.id for effect in effects}) != len(effects):
            raise ValueError("Use distinct effect IDs within each track.")
        return effects


class AudioTimeline(GainStage):
    """An editable mix on a preview-relative clock in seconds."""

    duration: float = Field(gt=0)
    tracks: list[AudioTrack] = Field(min_length=1)
    ceiling_db: float = Field(default=-1.5, ge=-24, le=0)

    @model_validator(mode="after")
    def distinct_tracks(self):
        if len({track.name for track in self.tracks}) != len(self.tracks):
            raise ValueError("Use distinct audio track names.")
        return self
