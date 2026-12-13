"""Compose premultiplied visual layers on one output frame."""

from typing import Iterable

import numpy as np

from clipflow.contracts.compositing import BlendMode
from clipflow.rendering.blend import BlendSpace
from clipflow.rendering.layer_merge import merge_layer


def composite_frame(
    layers: Iterable[np.ndarray],
    *,
    blend_mode: BlendMode = "normal",
    strength: float = 1.0,
    space: BlendSpace = "rgb",
) -> np.ndarray:
    """Apply source-over from bottom to top, without modifying input layers.

    Each HÃ—WÃ—4 float32 picture uses the same channel space and premultiplied
    color, with alpha in [0, 1]. The result owns its storage and retains alpha.
    Non-normal modes use normalized RGB or limited-range YUV with the named matrix.
    """
    if not 0 <= strength <= 1:
        raise ValueError("Blend strength must stay in [0, 1].")
    output = None
    for layer in layers:
        if (
            not isinstance(layer, np.ndarray)
            or layer.ndim != 3
            or layer.shape[2] != 4
            or layer.dtype != np.float32
            or not layer.size
        ):
            raise ValueError("Expected a nonempty float32 four-channel layer.")
        if output is not None and layer.shape != output.shape:
            raise ValueError("Layer canvas sizes must match.")
        if not np.isfinite(layer).all():
            raise ValueError("Layer channels must be finite.")
        alpha = layer[:, :, 3:]
        # Convolution and shutter averaging can round opaque alpha slightly above one.
        if alpha.min() < 0 or alpha.max() > 1 + 1e-5:
            raise ValueError("Layer alpha outside [0, 1].")
        if output is None:
            output = layer.copy()
            np.minimum(output[..., 3], 1, out=output[..., 3])
        else:
            merge_layer(output, layer, blend_mode=blend_mode, strength=strength, space=space)
    if output is None:
        raise ValueError("Expected at least one layer.")
    return output
