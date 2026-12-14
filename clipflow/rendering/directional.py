"""Share reflected spatial sampling between float image renderers."""

import cv2
import numpy as np


def offset(channel: np.ndarray, x: float, y: float) -> np.ndarray:
    """Translate one or more channels by a pixel offset with reflected edges."""
    h, w = channel.shape[:2]
    return cv2.warpAffine(channel, np.float32([[1, 0, x], [0, 1, y]]), (w, h), borderMode=cv2.BORDER_REFLECT_101)


def directional_blur(image: np.ndarray, length: float, angle_deg: float) -> np.ndarray:
    """Average 13 offsets along a line measured in short sides, clockwise from +x."""
    if not length:
        return image
    side = min(image.shape[:2])
    theta = np.deg2rad(angle_deg)
    total = np.zeros_like(image)
    samples = 13
    for t in np.linspace(-.5, .5, samples):
        d = t * length * side
        total += offset(image, np.cos(theta) * d, np.sin(theta) * d)
    return total / samples
