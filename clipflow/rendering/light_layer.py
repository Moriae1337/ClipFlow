"""Adapt shared RGB kernels to premultiplied stack layers."""

import numpy as np

from clipflow.contracts.light_effects import LightSample
from clipflow.rendering.blend import BlendSpace, _encode, _rgb
from clipflow.rendering.light_effects import process_light


def light_layer(layer: np.ndarray, op: LightSample, space: BlendSpace) -> np.ndarray:
    """Retain input coverage and exclude hidden RGB from neighboring samples."""
    if not op.mix or not op.params.get("intensity", 1):
        return layer
    if op.kind == "rgb_split" and not (op.params["offset_x"] or op.params["offset_y"]):
        return layer
    alpha = layer[..., 3:]
    if not alpha.any():
        return layer
    rgb = _rgb(layer, space)
    rgb[alpha[..., 0] == 0] = 0
    processed = np.clip(process_light(rgb, op.kind, op.params, op.tint), 0, 1)
    mixed = rgb + (processed - rgb) * op.mix
    result = layer.copy()
    result[..., :3] = _encode(mixed, space) * alpha
    return result
