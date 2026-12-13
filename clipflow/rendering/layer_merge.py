"""Share coverage and source-over arithmetic across prepared layer renderers."""

import numpy as np

from clipflow.contracts.compositing import BlendMode
from clipflow.rendering.blend import BlendSpace, blend_source


def apply_matte(image: np.ndarray, coverage: np.ndarray, strength: float) -> np.ndarray:
    """Scale premultiplied color and alpha by a validated H×W coverage field."""
    factor = (1 - strength) + strength * coverage.astype(np.float32, copy=False)
    return image * factor[..., None]


def merge_layer(
    output: np.ndarray,
    layer: np.ndarray,
    *,
    blend_mode: BlendMode = "normal",
    strength: float = 1.0,
    space: BlendSpace = "rgb",
) -> None:
    """Merge a validated premultiplied layer into a separate writable accumulator.

    :param output: Modified in place. Must not share storage with the source.
    :param strength: Blend mix in [0, 1], independent of source opacity.
    """
    if blend_mode != "normal" and strength:
        layer = blend_source(output, layer, blend_mode, strength, space)
    # Filtered transition layers can exceed unit alpha by a rounding error.
    output *= 1 - np.minimum(layer[..., 3:], 1)
    output += layer
    np.minimum(output[..., 3], 1, out=output[..., 3])
