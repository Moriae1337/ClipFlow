"""Editor-independent stereo audio events and automation."""

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from clipflow.core.contracts.scalar_curve import ScalarCurve, keep_within


class _AudioModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class AudioLock(_AudioModel):
    """Identify a checked audio.json and its rendered WAV by SHA-256."""

    path: str = Field(min_length=1)
    version: str = Field(pattern=r"^[0-9a-f]{64}$")
    master_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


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
    pitch_semitones: Union[Annotated[float, Field(ge=-12, le=12)], ScalarCurve] = 0
    tempo: Union[Annotated[float, Field(ge=0.5, le=2)], ScalarCurve] = 1
    preserve_formants: bool = False
    reverse: bool = False
    anchor: Literal["start", "peak", "energy"] = "start"
    fade_in: float = Field(default=0, ge=0)
    fade_out: float = Field(default=0, ge=0)
    pan: Union[Annotated[float, Field(ge=-1, le=1)], ScalarCurve] = 0
    duck_db: float = Field(default=0, ge=-60, le=0)
    duck_ramp: float = Field(default=0.08, ge=0)
    normalize: Optional[Literal["peak", "rms"]] = None
    level_db: float = Field(default=-18, ge=-100, le=0)
    highpass: Optional[float] = Field(default=None, gt=0, lt=24000)
    lowpass: Optional[float] = Field(default=None, gt=0, lt=24000)

    @field_validator("pitch_semitones", "tempo", "pan")
    @classmethod
    def valid_curve(cls, value: Union[float, ScalarCurve], info: ValidationInfo) -> Union[float, ScalarCurve]:
        limits = {"pitch_semitones": (-12, 12), "tempo": (0.5, 2), "pan": (-1, 1)}
        name = str(info.field_name)
        return keep_within(name, value, *limits[name])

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
    dialogue_processing: bool = Field(
        default=False, exclude_if=lambda value: not value,
        description="Level isolated speech and group music dips across short pauses on a voice track.",
    )
    events: list[AudioEvent] = Field(min_length=1)

    @model_validator(mode="after")
    def voice_only(self):
        if self.dialogue_processing and self.role != "voice":
            raise ValueError("Dialogue processing requires a voice track.")
        return self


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
