"""Convolve a premultiplied layer with a uniform aperture."""

from math import ceil, cos, pi, radians, sin

import cv2
import numpy as np


def _aperture(radius: float, blades: int, rotation_deg: float) -> np.ndarray:
    """Approximate pixel coverage with a one-pixel ramp at the aperture boundary."""
    extent = ceil(radius)
    x = np.arange(-extent, extent + 1, dtype=np.float64)[None, :]
    y = x.T
    if blades:
        # Edge normals lie halfway between successive vertices.
        distance = np.full((x.size, x.size), np.inf)
        apothem = radius * cos(pi / blades)
        for i in range(blades):
            angle = radians(rotation_deg % 360) + (2 * i + 1) * pi / blades
            np.minimum(distance, apothem - x * cos(angle) - y * sin(angle), out=distance)
    else:
        distance = radius - np.hypot(x, y)
    weights = np.clip(distance + 0.5, 0, 1)
    return (weights / weights.sum()).astype(np.float32)


def camera_lens_blur(image: np.ndarray, radius_px: float, blades: int, rotation_deg: float) -> np.ndarray:
    """Spread each pixel over a disk or polygon with clockwise vertex rotation."""
    if not radius_px:
        return image
    kernel = _aperture(radius_px, blades, rotation_deg)
    # OpenCV correlates. Reverse the kernel to preserve odd-sided aperture orientation.
    out = cv2.filter2D(image, -1, kernel[::-1, ::-1], borderType=cv2.BORDER_REFLECT_101)
    if out.shape[2] == 4:
        np.clip(out[..., 3], 0, 1, out=out[..., 3])
    return out
