"""Remap mask levels and repair isolated regions of eight-bit coverage."""

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator


class MatteCleanup(BaseModel):
    """Set normalized black and white points and inclusive component areas in pixels."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    clip_black: float = Field(default=0.0, strict=True, ge=0, le=1)
    clip_white: float = Field(default=1.0, strict=True, ge=0, le=1)
    remove_speckles_px: StrictInt = Field(default=0, ge=0)
    fill_holes_px: StrictInt = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check_levels(self) -> "MatteCleanup":
        if self.clip_black * 255 >= self.clip_white * 255:
            raise ValueError("clip_black must be less than clip_white.")
        return self


def _repair(mask: np.ndarray, *, bright: bool, limit: int) -> None:
    """Replace small eight-connected components away from all four borders in place."""
    selected = mask >= 128 if bright else mask < 128
    _, labels, stats, _ = cv2.connectedComponentsWithStats(selected.astype(np.uint8), connectivity=8)
    x, y, width, height, area = stats.T
    replace = (area <= limit) & (x > 0) & (y > 0) & (x + width < mask.shape[1]) & (y + height < mask.shape[0])
    replace[0] = False
    if replace.any():
        mask[replace[labels]] = 0 if bright else 255


def clean_matte(mask: np.ndarray, settings: MatteCleanup) -> np.ndarray:
    """Return independent coverage after levels, speck removal and hole filling.

    Area operations classify at 128 without binarizing unaffected pixels.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or not mask.size or mask.dtype != np.uint8:
        raise ValueError("Expected a nonempty 2D uint8 mask.")
    low, high = settings.clip_black, settings.clip_white
    if low == 0 and high == 1:
        result = mask.copy()
    else:
        # Work in code values so an exact midpoint stays on the 128 side of the threshold.
        black, white = low * 255, high * 255
        levels = np.clip(np.arange(256), black, white)
        lut = np.rint((levels - black) / (white - black) * 255).astype(np.uint8)
        result = cv2.LUT(mask, lut)
    if settings.remove_speckles_px:
        _repair(result, bright=True, limit=settings.remove_speckles_px)
    if settings.fill_holes_px:
        _repair(result, bright=False, limit=settings.fill_holes_px)
    return result
