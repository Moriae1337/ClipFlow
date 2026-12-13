"""Generate reusable eight-bit masks from straight RGB or RGBA pixels."""

from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator


class KeyRecipe(BaseModel):
    """Select a signal and map its normalized low and high thresholds to coverage."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    kind: Literal["luma", "chroma", "color", "alpha"]
    color: tuple[StrictInt, StrictInt, StrictInt] = (0, 255, 0)
    low: float = Field(default=0.1, ge=0, le=1, strict=True)
    high: float = Field(default=0.3, ge=0, le=1, strict=True)
    invert: StrictBool = False

    @model_validator(mode="after")
    def check_range(self) -> "KeyRecipe":
        if self.low >= self.high or any(not 0 <= c <= 255 for c in self.color):
            raise ValueError("Expected low < high and RGB components in [0, 255].")
        return self


def _ramp(signal: np.ndarray, low: float, high: float) -> np.ndarray:
    """Normalize a temporary signal in place."""
    signal -= low
    signal /= high - low
    return np.clip(signal, 0, 1, out=signal)


def key_mask(
    frame: np.ndarray,
    *,
    kind: str,
    color: tuple[int, int, int] = (0, 255, 0),
    low: float = 0.1,
    high: float = 0.3,
    invert: bool = False,
) -> np.ndarray:
    """Return a uint8 mask from straight RGB(A) without modifying the frame.

    Luma uses encoded Rec.709 coefficients. Chroma keeps pixels away from the
    key in Cb/Cr. Color selects nearby RGB pixels. Only alpha reads opacity.
    """
    recipe = KeyRecipe(kind=kind, color=color, low=low, high=high, invert=invert)
    if (
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.ndim != 3
        or frame.shape[2] not in (3, 4)
        or not frame.size
    ):
        raise ValueError("Expected a nonempty uint8 RGB or RGBA frame.")
    if kind == "alpha":
        if frame.shape[2] != 4:
            raise ValueError("Alpha requires RGBA input.")
        alpha = frame[..., 3]
        return 255 - alpha if invert else alpha.copy()

    r, g, b = (channel.astype(np.float32) for channel in cv2.split(frame)[:3])
    if kind == "luma":
        signal = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255
    else:
        r -= recipe.color[0]
        g -= recipe.color[1]
        b -= recipe.color[2]
        if kind == "chroma":
            y = 0.2126 * r + 0.7152 * g + 0.0722 * b
            signal = cv2.magnitude((b - y) / 1.8556, (r - y) / 1.5748) / 255
        else:
            signal = np.sqrt((r * r + g * g + b * b) / (3 * 255**2))
    coverage = _ramp(signal, recipe.low, recipe.high)
    if (kind == "color") != invert:
        coverage = 1 - coverage
    return np.rint(255 * coverage).astype(np.uint8)
