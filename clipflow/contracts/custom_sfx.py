"""Portable controls and identities for generated sound effects."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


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
