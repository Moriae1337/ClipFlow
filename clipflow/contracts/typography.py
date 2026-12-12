"""Editable, frame-based typography independent of the output editor."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Title(BaseModel):
    """One line on [start, end) frames. x and y are the resting baseline center in pixels."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    text: str = Field(min_length=1, max_length=160)
    font: str = Field(min_length=1, description="Workspace TTF/OTF path or installed font filename.")
    size: int = Field(ge=1, le=1024)
    color: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    x: int
    y: int
    from_dx: int = Field(default=0, ge=-8192, le=8192)
    from_dy: int = Field(default=0, ge=-8192, le=8192)
    entry_frames: int = Field(default=0, ge=0, description="Offset to the resting keyframe.")
    letter_delay: int = Field(default=0, ge=0, description="Frames between successive non-space characters.")
    weight: Optional[int] = Field(default=None, ge=1, le=1000)
    from_weight: Optional[int] = Field(default=None, ge=1, le=1000)
    curve: Literal["linear", "smoothstep"] = "smoothstep"
    samples: int = Field(default=1, ge=1, le=16)
    shutter_degrees: float = Field(default=180, ge=0, le=360)

    @model_validator(mode="after")
    def valid_span(self):
        if not self.text.strip() or not self.text.isprintable() or self.end <= self.start:
            raise ValueError("Use one printable line and a positive frame interval")
        if self.from_weight is not None and self.weight is None:
            raise ValueError("from_weight needs a final weight")
        if not self.entry_frames and (self.from_dx or self.from_dy or self.from_weight is not None):
            raise ValueError("Motion or a weight transition needs entry_frames")
        if self.start + self.last_delay >= self.end:
            raise ValueError("The last letter would start outside the title")
        return self

    @property
    def characters(self) -> str:
        return "".join(self.text.split())

    @property
    def last_delay(self) -> int:
        return (len(self.characters) - 1) * self.letter_delay


class TypographyPlan(BaseModel):
    """Order titles from bottom to top. Reading thresholds are advisory milliseconds."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    titles: list[Title] = Field(min_length=1, max_length=128)
    min_hold_ms: float = Field(default=300, ge=0)
    ms_per_character: float = Field(default=1000 / 30, ge=0)
