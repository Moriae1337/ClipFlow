"""Render tinted flashes and wrap background light onto a foreground layer."""

import numpy as np

from clipflow.core.contracts.effects.lights import LightSample
from clipflow.picture.rendering.raster.blend import BlendSpace, encode_rgb, hex_color, straight_rgb
from clipflow.picture.rendering.raster.blurs import soften


def light_layer(layer: np.ndarray, op: LightSample, space: BlendSpace) -> np.ndarray:
    """Mix a flash in straight RGB while preserving layer coverage."""
    if not op.mix:
        return layer
    alpha = layer[..., 3:]
    rgb = straight_rgb(layer, space)
    color = hex_color(op.tint or "#FFFFFF")
    result = layer.copy()
    result[..., :3] = encode_rgb(rgb + (color - rgb) * op.mix, space) * alpha
    return result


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
    light = soften(straight_rgb(background, space) * visible, sigma)
    active = (alpha[..., 0] > 0) & (light.max(axis=2) > 0)
    if not active.any():
        return foreground
    color = straight_rgb(foreground[active], space)
    lit = color + (1 - color) * np.minimum(1, light[active] * intensity)
    result = foreground.copy()
    result[active, :3] = encode_rgb(lit, space) * alpha[active]
    return result
