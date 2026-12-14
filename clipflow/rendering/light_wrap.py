"""Use visible background illumination on the inside of a foreground silhouette."""

import numpy as np

from clipflow.rendering.blend import BlendSpace, _encode, _rgb
from clipflow.rendering.sharpen import soften


def light_wrap(
    background: np.ndarray, foreground: np.ndarray, radius: float, intensity: float, space: BlendSpace
) -> np.ndarray:
    """Spread only uncovered background light, preserving foreground coverage."""
    sigma = radius * min(foreground.shape[:2])
    if sigma < 0.1 or not intensity:
        return foreground
    alpha = foreground[..., 3:]
    visible = background[..., 3:] * (1 - np.minimum(1, alpha))
    if not visible.any() or not alpha.any():
        return foreground
    light = soften(_rgb(background, space) * visible, sigma)
    active = (alpha[..., 0] > 0) & (light.max(axis=2) > 0)
    if not active.any():
        return foreground
    color = _rgb(foreground[active], space)
    lit = color + (1 - color) * np.minimum(1, light[active] * intensity)
    result = foreground.copy()
    result[active, :3] = _encode(lit, space) * alpha[active]
    return result
