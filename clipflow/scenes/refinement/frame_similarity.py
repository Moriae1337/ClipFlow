"""Frame similarity measurements for repeated-frame detection."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrameSimilarity:
    """Pixel differences between two equally sized BGR frames."""

    mean_difference: float
    changed_ratio: float


def measure_frame_similarity(
    first: np.ndarray,
    second: np.ndarray,
    *,
    pixel_threshold: int = 8,
) -> FrameSimilarity:
    """Measure absolute pixel changes between two BGR frames.

    :param pixel_threshold: Channel difference above which a pixel changed.
    :raises ValueError: If frames or the threshold are invalid.
    """
    import cv2

    if (
        first.shape != second.shape
        or first.ndim != 3
        or first.shape[2] != 3
        or first.size == 0
        or first.dtype != np.uint8
        or second.dtype != np.uint8
    ):
        raise ValueError("Expected matching nonempty uint8 BGR frames.")

    if type(pixel_threshold) is not int or not 0 <= pixel_threshold <= 255:
        raise ValueError("Pixel threshold must be an integer from 0 to 255.")

    difference = cv2.absdiff(first, second)
    changed = difference.max(axis=2) > pixel_threshold

    return FrameSimilarity(
        mean_difference=float(difference.mean()),
        changed_ratio=float(changed.mean()),
    )
