"""Apply centered rectangular averages with continuous edge weights."""

import cv2
import numpy as np


def _axis(image: np.ndarray, radius: float, horizontal: bool) -> np.ndarray:
    """Give the two outermost texels fractional coverage between integer radii."""
    if radius == 0:
        return image
    whole = int(radius)
    size = 2 * whole + 1
    kernel = (size, 1) if horizontal else (1, size)
    inner = cv2.blur(image, kernel, borderType=cv2.BORDER_REFLECT_101) if whole else image
    fraction = radius - whole
    if not fraction:
        return inner
    larger = (size + 2, 1) if horizontal else (1, size + 2)
    outer = cv2.blur(image, larger, borderType=cv2.BORDER_REFLECT_101)
    # Compensate for the different normalization of the two box averages.
    weight = fraction * (size + 2) / (size + 2 * fraction)
    return cv2.addWeighted(inner, 1 - weight, outer, weight, 0)


def box_blur(image: np.ndarray, radius_x_px: float, radius_y_px: float, passes: int) -> np.ndarray:
    """Average premultiplied channels over each axis for the requested passes."""
    for _ in range(passes):
        image = _axis(image, radius_x_px, True)
        image = _axis(image, radius_y_px, False)
    return image
