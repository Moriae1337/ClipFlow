"""Measure individual channels of full-range RGB frames."""
import numpy as np


def measure_rgb(rgb: np.ndarray, *, bit_depth: int) -> dict:
    """Measure native means and endpoint percentages for each full-range RGB channel.

    :param rgb: Nonempty height × width × 3 array of unpacked unsigned R, G, B codes.
    :returns: Per-channel statistics where black_pct and white_pct count exact endpoints.
    """
    if not isinstance(bit_depth, int) or bit_depth not in (8, 10):
        raise ValueError("Expected 8 or 10 bits")
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError("Expected a nonempty RGB frame with three channels")
    maximum = (1 << bit_depth) - 1
    if rgb.dtype.kind != "u" or rgb.itemsize * 8 < bit_depth or rgb.max() > maximum:
        raise ValueError("Expected unpacked unsigned codes within the declared depth")
    return {
        name: {
            "mean": float(channel.mean()),
            "black_pct": float((channel == 0).mean() * 100),
            "white_pct": float((channel == maximum).mean() * 100),
        }
        for name, channel in zip("RGB", np.moveaxis(rgb, -1, 0))
    }
