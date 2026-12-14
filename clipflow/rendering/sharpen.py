"""Apply unsharp masking in the caller's working channel space."""

import cv2
import numpy as np


def soften(image: np.ndarray, sigma: float) -> np.ndarray:
    """Blur float channels using a reduced working size for broad kernels."""
    if sigma < .1:
        return image
    # Keep broad halos affordable on high resolution footage.
    h, w = image.shape[:2]
    if sigma > 12:
        size = (max(1, round(w * 12 / sigma)), max(1, round(h * 12 / sigma)))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(small, (0, 0), sigma * size[0] / w, sigmaY=sigma * size[1] / h)
        return cv2.resize(soft, (w, h))
    return cv2.GaussianBlur(image, (0, 0), sigma)


def sharpen(image: np.ndarray, radius: float, amount: float) -> np.ndarray:
    """Enhance detail in RGB or premultiplied four-channel data without clipping.

    Radius is Gaussian sigma in short-side fractions. The caller controls output range.
    """
    sigma = radius * min(image.shape[:2])
    if not amount or sigma < 0.1:
        return image
    soft = soften(image, sigma)
    if image.shape[2] == 3:
        return image + (image - soft) * amount

    # Normalize by blurred coverage so a mask edge alone creates no detail.
    color, alpha = image[..., :3], image[..., 3:]
    coverage = soft[..., 3:]
    reference = soft[..., :3]
    np.divide(reference, coverage, out=reference, where=coverage > 0)
    reference *= alpha
    out = image.copy()
    out[..., :3] += (color - reference) * amount
    return out
