"""Sample optical channel separation while retaining original layer coverage."""

import cv2
import numpy as np

from clipflow.contracts.chromatic_aberration import AberrationSample
from clipflow.rendering.blend import BlendSpace, _encode, _rgb


def chromatic_aberration(layer: np.ndarray, op: AberrationSample, space: BlendSpace) -> np.ndarray:
    """Sample premultiplied red and blue with reflected borders and alpha normalization."""
    if not op.amount:
        return layer
    h, w = layer.shape[:2]
    alpha = layer[..., 3]
    rgb = _rgb(layer, space)
    for channel, offset in ((0, op.amount), (2, -op.amount)):
        matrix = np.array([[1 - offset, 0, offset * op.x_px], [0, 1 - offset, offset * op.y_px]])
        pair = np.stack((rgb[..., channel] * alpha, alpha), axis=-1)
        warped = cv2.warpAffine(
            pair,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # Keep the local channel where the displaced sample has no coverage.
        np.divide(warped[..., 0], warped[..., 1], out=rgb[..., channel], where=warped[..., 1] > 0)
    result = layer.copy()
    result[..., :3] = _encode(rgb, space) * alpha[..., None]
    return result
