"""Remove green or blue spill from premultiplied layer colors."""

from typing import Optional

import cv2
import numpy as np

from clipflow.contracts.despill import Despill


def apply_despill(
    image: np.ndarray,
    settings: Despill,
    *,
    strength: float,
    object_alpha: np.ndarray,
    protection: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Correct a validated float32 RGBA layer without mutating source pixels.

    :param object_alpha: Canvas coverage after masks, before presentation opacity.
    :param protection: Normalized coverage where one fully preserves the source.
    """
    target, other = (1, 2) if settings.screen == "green" else (2, 1)
    # Channel differences scale with alpha, so no division at soft edges is needed.
    excess = image[..., target] - np.maximum(image[..., 0], image[..., other])
    np.maximum(excess, 0, out=excess)
    excess *= strength
    if settings.scope == "edge":
        size = 2 * settings.edge_width_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        excess *= cv2.erode(object_alpha, kernel) < 1
    if protection is not None:
        excess *= 1 - protection
    result = image.copy()
    result[..., target] -= excess
    return result
