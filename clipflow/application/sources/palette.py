"""Summarize full-range RGB previews as weighted display colors."""
import numpy as np
from PIL import Image


def measure_palette(rgb: np.ndarray, *, bit_depth: int, colors: int = 5) -> list[dict]:
    """Group similar RGB pixels and return up to eight swatches in descending area.

    :param rgb: Nonempty height × width × 3 array of unpacked, full-range RGB codes.
    :returns: Eight-bit hex representatives and pixel shares in percent.
    """
    if not isinstance(bit_depth, int) or bit_depth not in (8, 10):
        raise ValueError("Expected 8 or 10 bits")
    if isinstance(colors, bool) or not isinstance(colors, int) or not 1 <= colors <= 8:
        raise ValueError("Expected 1 to 8 colors")
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError("Expected a nonempty RGB frame with three channels")
    if rgb.dtype.kind != "u" or rgb.itemsize * 8 < bit_depth or rgb.max() >= 2 ** bit_depth:
        raise ValueError("Expected unpacked unsigned codes within the declared depth")
    if bit_depth == 10:
        rgb = (rgb.astype(np.uint32) * 255 + 511) // 1023
    groups = Image.fromarray(rgb.astype(np.uint8, copy=False)).quantize(
        colors=colors, method=Image.Quantize.MAXCOVERAGE, kmeans=1, dither=Image.Dither.NONE,
    )
    counts = groups.convert("RGB").getcolors(maxcolors=colors)
    size = rgb.shape[0] * rgb.shape[1]
    return [
        {"hex": "#%02X%02X%02X" % color, "share_pct": 100 * count / size}
        for count, color in sorted(counts, key=lambda item: (-item[0], item[1]))
    ]
