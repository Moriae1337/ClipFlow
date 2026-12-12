"""Select source hues and adjust graded colors in the shared LUT."""
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class _HueRange(BaseModel):
    """Select original hues using a soft angular range and chroma floor."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    hue: float = Field(ge=0, lt=360)
    radius: float = Field(default=8, ge=0, le=180)
    feather: float = Field(default=8, gt=0, le=180)
    min_chroma: float = Field(default=0.08, ge=0, lt=1)

    def _weights(self, hue: np.ndarray, chroma: np.ndarray) -> np.ndarray:
        """Use the shortest hue distance across the red wraparound."""
        distance = np.abs((hue - self.hue + 180) % 360 - 180)
        weight = _smooth((self.radius + self.feather - distance) / self.feather)
        weight *= _smooth((chroma - self.min_chroma) / min(0.08, 1 - self.min_chroma))
        return weight


class ColorMask(_HueRange):
    """Limit the entire grade to a source hue range."""

    def weights(self, source: np.ndarray) -> np.ndarray:
        """Return a column of weights for original RGB samples."""
        return self._weights(_hls(source)[:, 0], np.ptp(source, axis=1))[:, None]


class SelectiveColor(_HueRange):
    """Select a source hue in degrees, optionally restore source RGB, then adjust HSL."""

    restore: float = Field(default=0, ge=0, le=1)
    hue_shift: float = Field(default=0, ge=-180, le=180)
    saturation: float = Field(default=1, ge=0, le=2)
    lightness: float = Field(default=0, ge=-1, le=1)


Selections = Optional[list[SelectiveColor]]


def _smooth(x: np.ndarray) -> np.ndarray:
    """Ease from zero to one with flat endpoints."""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _hls(rgb: np.ndarray) -> np.ndarray:
    """Convert normalized RGB triplets to OpenCV HLS with hue in degrees."""
    import cv2

    return cv2.cvtColor(rgb.astype(np.float32)[None, :, :], cv2.COLOR_RGB2HLS)[0]


def apply_selective(source: np.ndarray, graded: np.ndarray, rules: list[SelectiveColor]) -> np.ndarray:
    """Apply rules in order, always measuring hue and chroma on the original cube."""
    import cv2

    hue = _hls(source)[:, 0]
    chroma = np.ptp(source, axis=1)
    result = graded.copy()
    for rule in rules:
        weight = rule._weights(hue, chroma)
        active = weight > 0
        if not active.any():
            continue
        current = result[active]
        target = current + rule.restore * (source[active] - current)
        if rule.hue_shift or rule.saturation != 1 or rule.lightness:
            values = _hls(target)
            values[:, 0] = (values[:, 0] + rule.hue_shift) % 360
            values[:, 1] = np.clip(values[:, 1] + rule.lightness, 0, 1)
            values[:, 2] = np.clip(values[:, 2] * rule.saturation, 0, 1)
            target = cv2.cvtColor(values[None, :, :], cv2.COLOR_HLS2RGB)[0].clip(0, 1)
        result[active] = current + weight[active, None] * (target - current)
    return result
