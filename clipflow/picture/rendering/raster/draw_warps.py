"""Resample a premultiplied layer through geometric warps."""

from math import cos, hypot, radians, sin

import cv2
import numpy as np

from clipflow.core.contracts.effects.transform import TransformSample
from clipflow.picture.rendering.raster.fields import cached_field, pixel_axes

Quad = tuple[tuple[float, float], ...]
TILE_BORDERS = {"mirror": cv2.BORDER_REFLECT, "repeat": cv2.BORDER_WRAP, "transparent": cv2.BORDER_CONSTANT}


def transform_matrix(op: TransformSample) -> np.ndarray:
    """Convert the forward transform from pixel centers to OpenCV pixel indices."""
    angle = radians(op.rotation_deg)
    c, s = op.scale * cos(angle), op.scale * sin(angle)
    x, y = op.map_point(0.5, 0.5)
    return np.array([[c, -s, x - 0.5], [s, c, y - 0.5]])


def corner_pin(image: np.ndarray, corners: Quad) -> np.ndarray:
    """Project the layer onto a clockwise quad and clip coverage to its edges.

    Args:
        corners: Pixel-center destinations from top left. The layer's own edges leave it unchanged.
    """
    h, w = image.shape[:2]
    source = ((-0.5, -0.5), (w - 0.5, -0.5), (w - 0.5, h - 0.5), (-0.5, h - 0.5))
    if corners == source:
        return image
    matrix = cv2.getPerspectiveTransform(np.array(source, np.float32), np.array(corners, np.float32))
    result = cv2.warpPerspective(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    result *= _corner_coverage(corners, w, h)[..., None]
    return result


@cached_field
def _corner_coverage(corners: Quad, w: int, h: int) -> np.ndarray:
    # Pixel-wide edge coverage prevents back-projection beyond the vanishing line.
    x, y = pixel_axes(h, w)
    alpha = np.ones((h, w), np.float32)
    for i, (bx, by) in enumerate(corners):
        ax, ay = corners[i - 1]
        dx, dy = bx - ax, by - ay
        distance = ((y - ay) * dx - (x - ax) * dy) / hypot(dx, dy)
        np.minimum(alpha, distance + 0.5, out=alpha)
    return np.maximum(alpha, 0, out=alpha)
