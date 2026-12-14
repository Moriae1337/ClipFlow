"""Sample radial zoom on float RGB or premultiplied four-channel layers."""

import cv2
import numpy as np


def zoom_blur(image: np.ndarray, amount: float, center_x: float, center_y: float) -> np.ndarray:
    """Average 13 scales from 1 to 1 + amount around normalized canvas coordinates."""
    if not amount:
        return image
    h, w = image.shape[:2]
    center = (center_x * w - .5, center_y * h - .5)
    total = np.zeros_like(image)
    samples = 13
    for t in np.linspace(-.5, .5, samples):
        matrix = cv2.getRotationMatrix2D(center, 0, 1 + amount * (t + .5))
        total += cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return total / samples
