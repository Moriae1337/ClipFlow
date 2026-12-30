"""Unpack planar video in parallel bands."""

import numpy as np
from numba import njit


@njit(nogil=True, cache=True, error_model="numpy")
def unpack(luma, u, v, out):
    """Replicate each chroma sample over its 2x2 block while converting to float."""
    for y in range(len(luma)):
        for x in range(luma.shape[1]):
            out[y, x, 0] = luma[y, x]
            out[y, x, 1] = u[y // 2, x // 2]
            out[y, x, 2] = v[y // 2, x // 2]
            out[y, x, 3] = np.float32(1)
