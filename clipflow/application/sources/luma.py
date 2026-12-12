"""Measure luma on decoded Y planes without RGB conversion."""
from typing import Optional

import numpy as np


def measure_luma(y: np.ndarray, *, bit_depth: int, color_range: Optional[str]) -> dict:
    """Measure a single unpacked Y plane in native codes and percent of nominal span.

    :param color_range: FFprobe tv or pc tag. Other tags leave percentages unknown.
    :returns: Unclamped levels. Excursions beyond nominal bounds do not prove clipping.
    """
    if not isinstance(bit_depth, int) or bit_depth not in (8, 10):
        raise ValueError("Expected 8 or 10 bits")
    if (y.ndim != 2 or not y.size or y.dtype.kind != "u"
            or y.itemsize * 8 < bit_depth or y.max() >= 2 ** bit_depth):
        raise ValueError("Expected an unpacked unsigned Y plane within the declared depth")

    p01, p50, p99 = np.percentile(y, [1, 50, 99]).tolist()
    codes = {"min": int(y.min()), "p01": p01, "p50": p50, "p99": p99,
             "max": int(y.max()), "mean": float(y.mean())}
    scale = 1 << (bit_depth - 8)
    bounds = {"tv": (16 * scale, 235 * scale), "pc": (0, 2 ** bit_depth - 1)}
    result = {"bit_depth": bit_depth, "color_range": color_range, "codes": codes,
              "nominal_pct": None, "below_pct": None, "above_pct": None}
    if color_range in bounds:
        low, high = bounds[color_range]
        result["nominal_pct"] = {k: (v - low) * 100 / (high - low) for k, v in codes.items()}
        result["below_pct"] = float((y < low).mean() * 100)
        result["above_pct"] = float((y > high).mean() * 100)
    return result
