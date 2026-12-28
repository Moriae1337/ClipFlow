"""Build and refine masks: color and brightness keys, cleanup and edges."""

from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from clipflow.picture.segmentation.storage import check_mask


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
    recipe = KeyRecipe.model_validate(dict(kind=kind, color=color, low=low, high=high, invert=invert))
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


def _interior_components(mask: np.ndarray, bright: bool):
    """Label eight-connected regions away from all four borders."""
    selected = mask >= 128 if bright else mask < 128
    _, labels, stats, _ = cv2.connectedComponentsWithStats(selected.astype(np.uint8), connectivity=8)
    x, y, width, height, area = stats.T
    inside = (x > 0) & (y > 0) & (x + width < mask.shape[1]) & (y + height < mask.shape[0])
    inside[0] = False
    return labels, area, inside


def enclosed_areas(mask: np.ndarray) -> np.ndarray:
    """Measure possible holes with the same threshold and connectivity as cleanup."""
    _, area, inside = _interior_components(mask, False)
    return area[inside]


def _repair(mask: np.ndarray, *, bright: bool, limit: int) -> None:
    """Replace interior components up to the requested area in place."""
    labels, area, inside = _interior_components(mask, bright)
    replace = inside & (area <= limit)
    if replace.any():
        mask[replace[labels]] = 0 if bright else 255


def clean_matte(mask: np.ndarray, settings: MatteCleanup) -> np.ndarray:
    """Return independent coverage after levels, speck removal and hole filling.

    Area operations classify at 128 without binarizing unaffected pixels.
    """
    check_mask(mask)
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


class MaskEdges(BaseModel):
    """Apply median smoothing, signed expansion and Gaussian feather in mask pixels."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    smooth_px: StrictInt = Field(default=0, ge=0, le=255)
    expansion_px: StrictInt = Field(default=0, ge=-1024, le=1024)
    feather_px: float = Field(default=0.0, strict=True, ge=0, le=512)


def refine_edges(mask: np.ndarray, settings: MaskEdges) -> np.ndarray:
    """Return independent coverage, preserving intermediate alpha values.

    Args:
        mask: Nonempty two-dimensional uint8 coverage.
        settings: Median radius, signed ellipse radius and Gaussian sigma in pixels.
    """
    check_mask(mask)
    result = mask.copy()
    if settings.smooth_px:
        result = cv2.medianBlur(result, 2 * settings.smooth_px + 1)
    if settings.expansion_px:
        size = 2 * abs(settings.expansion_px) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        operation = cv2.dilate if settings.expansion_px > 0 else cv2.erode
        result = operation(result, kernel)
    if settings.feather_px:
        result = cv2.GaussianBlur(result, (0, 0), settings.feather_px, borderType=cv2.BORDER_REPLICATE)
    return result
