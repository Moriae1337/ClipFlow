"""Reusable sound layers and audition requests."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.contracts.audio_timeline import AudioTrack


class SpeechRange(BaseModel):
    """A protected interval in base file seconds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class SfxVariant(BaseModel):
    """Sound tracks with event at values in seconds relative to the common cue."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    tracks: list[AudioTrack] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def independent_layers(self):
        if not self.name.strip() or len({t.name for t in self.tracks}) != len(self.tracks):
            raise ValueError("Supply a name and distinct layers.")
        for track in self.tracks:
            if track.role != "sfx" or not track.name.strip():
                raise ValueError("Select named SFX tracks only.")
            if any(getattr(effect, "sidechain_track", None) is not None for effect in track.effects):
                raise ValueError("External sidechains cannot travel with a sound recipe.")
            if any(e.duck_db or e.stem or e.blend or e.stem_offset is not None for e in track.events):
                raise ValueError("Remove stems and music ducking from SFX layers.")
        return self
