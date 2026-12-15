"""Editor-independent stereo audio events and automation."""

from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from clipflow.contracts.audio_effects import (
    AudioEffect,
    Compressor,
    ReverseDelay,
    ReverseReverb,
    Stutter,
    TapeStop,
)
from clipflow.contracts.scalar_curve import ScalarCurve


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

    @field_validator("pan")
    @classmethod
    def valid_pan(cls, value: Union[float, ScalarCurve]) -> Union[float, ScalarCurve]:
        if isinstance(value, ScalarCurve):
            for key in value.keys:
                for point in (key, key.incoming, key.outgoing):
                    if point is not None and not -1 <= point.value <= 1:
                        raise ValueError("Pan keys and handles must be between -1 and 1.")
        return value

    @field_validator("tempo")
    @classmethod
    def valid_tempo(cls, value: Union[float, ScalarCurve]) -> Union[float, ScalarCurve]:
        if isinstance(value, ScalarCurve):
            for key in value.keys:
                for point in (key, key.incoming, key.outgoing):
                    if point is not None and not 0.5 <= point.value <= 2:
                        raise ValueError("Tempo keys and handles must be between 0.5 and 2.")
        return value

    @field_validator("pitch_semitones")
    @classmethod
    def valid_pitch(cls, value: Union[float, ScalarCurve]) -> Union[float, ScalarCurve]:
        if isinstance(value, ScalarCurve):
            for key in value.keys:
                for point in (key, key.incoming, key.outgoing):
                    if point is not None and not -12 <= point.value <= 12:
                        raise ValueError("Pitch keys and handles must be within ±12 semitones.")
        return value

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

    def sidechains(self) -> set[str]:
        """Return the distinct control tracks required by active compressors."""
        return {e.sidechain_track for e in self.effects if isinstance(e, Compressor)
                and e.sidechain_track is not None and e.enabled and e.mix > 0}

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
        for track in self.tracks:
            for effect in track.effects:
                if isinstance(effect, ReverseDelay) and effect.at_s + effect.source_s > self.duration + 1e-9:
                    raise ValueError(f"Reverse delay {effect.id} needs audio beyond the timeline.")
                if isinstance(effect, ReverseReverb):
                    if effect.lead_s > effect.at_s:
                        raise ValueError(f"Reverse reverb {effect.id} starts before the timeline.")
                    if effect.at_s + effect.source_s > self.duration + 1e-9:
                        raise ValueError(f"Reverse reverb {effect.id} needs audio beyond the timeline.")
                if isinstance(effect, TapeStop) and effect.resume_s > self.duration:
                    raise ValueError(f"Tape stop {effect.id} resumes beyond the timeline.")
                if isinstance(effect, Stutter):
                    end = effect.start_s + sum(effect.pattern_beats) * 60 / effect.bpm
                    if end > self.duration + 1e-9:
                        raise ValueError(f"Stutter {effect.id} ends beyond the timeline.")
        self.render_order()
        return self

    def render_order(self) -> list[AudioTrack]:
        """Resolve sidechain sources before consumers without changing the saved order."""
        tracks = {track.name: track for track in self.tracks}
        dependencies = {name: sorted(track.sidechains()) for name, track in tracks.items()}
        for name, sources in dependencies.items():
            for source in sources:
                if source not in tracks:
                    raise ValueError(f"Unknown sidechain track {source!r} on {name!r}.")
        if not any(dependencies.values()):
            return self.tracks
        try:
            order = tuple(TopologicalSorter(dependencies).static_order())
        except CycleError as exc:
            raise ValueError("Sidechain cycle: " + " -> ".join(exc.args[1])) from exc
        return [tracks[name] for name in order]
