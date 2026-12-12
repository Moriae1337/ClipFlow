"""Describe a halo keyed by the source hue."""
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from clipflow.rendering.selective import ColorMask


class Glow(BaseModel):
    """Select source hues in degrees and spread a tinted halo in output pixels."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    hue: float = Field(ge=0, lt=360)
    hue_radius: float = Field(default=7, ge=0, le=180)
    feather: float = Field(default=8, gt=0, le=180)
    min_chroma: float = Field(default=0.18, ge=0, lt=1)
    radius: float = Field(default=20, gt=0, le=256)
    intensity: float = Field(default=0.8, ge=0, le=1)
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")
    blend_mode: Literal["screen", "add"] = "screen"

    def emission(self, source: np.ndarray) -> np.ndarray:
        """Color the soft source selection independently of the graded image."""
        mask = ColorMask(hue=self.hue, radius=self.hue_radius, feather=self.feather, min_chroma=self.min_chroma)
        tint = np.frombuffer(bytes.fromhex(self.tint[1:]), dtype=np.uint8) / 255
        return mask.weights(source) * tint
