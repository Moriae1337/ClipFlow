"""Refine eight-bit coverage without rerunning the mask generator."""

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictInt


class MaskEdges(BaseModel):
    """Apply median smoothing, signed expansion and Gaussian feather in mask pixels."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    smooth_px: StrictInt = Field(default=0, ge=0, le=255)
    expansion_px: StrictInt = Field(default=0, ge=-1024, le=1024)
    feather_px: float = Field(default=0.0, strict=True, ge=0, le=512)


def refine_edges(mask: np.ndarray, settings: MaskEdges) -> np.ndarray:
    """Return independent coverage, preserving intermediate alpha values.

    :param mask: Nonempty two-dimensional uint8 coverage.
    :param settings: Median radius, signed ellipse radius and Gaussian sigma in pixels.
    """
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a nonempty 2D uint8 mask.")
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
