"""Sound effect recipes, generator controls and audition requests."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from clipflow.core.contracts.sound.audio_timeline import AudioTrack


class SoundControls(BaseModel):
    """Invoke render(sample_rate, seed, **parameters) with scalar controls."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    parameters: dict[str, float | int | str | bool] = Field(max_length=64)
    seed: int = Field(default=0, ge=0, le=4294967295)
    peak_db: float = Field(default=-12, ge=-60, le=-3)

    @field_validator("parameters")
    @classmethod
    def portable(cls, values):
        for name, value in values.items():
            if not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,47}", name) or name in ("sample_rate", "seed"):
                raise ValueError("Use short, distinct control names.")
            if isinstance(value, str) and (len(value) > 128 or not value.isprintable()):
                raise ValueError("Use short printable control values.")
        return values


class SoundManifest(SoundControls):
    """Describe the generator, normalized PCM recording and search metadata."""

    format: Literal["clipflow.custom-sfx/1"] = "clipflow.custom-sfx/1"
    title: str = Field(min_length=1, max_length=80)
    description: str = Field(max_length=400)
    tags: list[str] = Field(max_length=24)
    samples: int = Field(ge=480, le=480000)
    channels: Literal[1, 2]
    sample_rate: Literal[48000] = 48000
    generator_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    wav_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    fingerprint: list[float] = Field(min_length=96, max_length=96)

    @field_validator("tags", "title", "description")
    @classmethod
    def labels(cls, value):
        for text in value if isinstance(value, list) else [value]:
            if not text.strip() or not text.isprintable() or (isinstance(value, list) and (
                len(text) > 48 or ";" in text
            )):
                raise ValueError("Use printable labels and short tags without semicolons.")
        return value


class SfxRecipe(BaseModel):
    """Replay one nonmusical effect from a versioned recipe."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)
    version: Literal["noise-v1"] = "noise-v1"
    kind: Literal["whoosh", "impact", "glitch", "wind", "crackle", "ui_click"]
    duration: float = Field(ge=0.01, le=10, description="Seconds before sample rounding.")
    brightness: float = Field(default=0.5, ge=0, le=1, description="Dark (0) to bright (1).")
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    peak_db: float = Field(default=-12, ge=-60, le=-3, description="Sample peak ceiling in dBFS.")

    @model_validator(mode="after")
    def check_length(self):
        limit = {"ui_click": 0.2, "impact": 1, "glitch": 2, "whoosh": 4}.get(self.kind, 10)
        if self.duration > limit:
            raise ValueError(f"{self.kind} duration must be at most {limit} seconds.")
        return self


class SfxWindow(BaseModel):
    """A matched interval in source seconds."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class SfxMatch(BaseModel):
    """Use only the path and matched window from a sound search result."""

    path: str = Field(min_length=1)
    best_window: SfxWindow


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
