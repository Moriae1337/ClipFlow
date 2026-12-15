"""Parameters for one local sound effect."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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
