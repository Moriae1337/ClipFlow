"""Describe a soft highlight bloom in graded SDR RGB."""
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class Bloom(BaseModel):
    """Blur graded highlights and composite them over the unblurred picture."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    threshold: float = Field(default=0.46, ge=0, lt=1)
    intensity: float = Field(default=0.35, ge=0, le=1)
    radius: float = Field(default=14, gt=0, le=256)
    softness: float = Field(default=0.18, gt=0, le=1)
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")
    blend_mode: Literal["screen", "add"] = "screen"

    def highlights(self, rgb: np.ndarray) -> np.ndarray:
        """Extract and tint highlights from normalized BT.709 RGB triplets."""
        y = rgb @ np.array([0.2126, 0.7152, 0.0722])
        t = np.clip((y - self.threshold) / min(self.softness, 1 - self.threshold), 0, 1)
        weight = t * t * (3 - 2 * t)
        tint = np.frombuffer(bytes.fromhex(self.tint[1:]), dtype=np.uint8) / 255
        return rgb * weight[:, None] * tint
