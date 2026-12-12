"""Measure chroma magnitude on paired, unpacked YUV samples."""
import numpy as np


def measure_chroma(u: np.ndarray, v: np.ndarray, *, bit_depth: int) -> dict:
    """Summarize chroma distance from neutral in native and 8-bit code units.

    :returns: Depth scaling preserves the input range and color matrix.
    """
    if not isinstance(bit_depth, int) or bit_depth not in (8, 10):
        raise ValueError("Expected 8 or 10 bits")
    if u.ndim != 2 or not u.size or u.shape != v.shape:
        raise ValueError("Expected matching nonempty U and V planes")
    for plane in (u, v):
        if (plane.dtype.kind != "u" or plane.itemsize * 8 < bit_depth
                or plane.max() >= 2 ** bit_depth):
            raise ValueError("Expected unpacked unsigned codes within the declared depth")

    scale = 1 << (bit_depth - 8)
    neutral = 128 * scale
    magnitude = np.hypot(u.astype(float) - neutral, v.astype(float) - neutral)
    p50, p90 = np.percentile(magnitude, [50, 90]).tolist()
    codes = {"mean": float(magnitude.mean()), "p50": p50, "p90": p90}
    return {"bit_depth": bit_depth, "codes": codes,
            "codes_8bit": {key: value / scale for key, value in codes.items()}}
