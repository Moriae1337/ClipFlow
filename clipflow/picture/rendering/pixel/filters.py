"""Full-resolution filters for premultiplied OpenCL layers."""

from math import ceil

import cv2
import numpy as np

from clipflow.core.contracts.effects.blur import (
    BoxBlurSample,
    CameraLensBlurSample,
    CompoundBlurSample,
    SpinBlurSample,
)
from clipflow.core.contracts.effects.stylization import StyleSample
from clipflow.picture.rendering.pixel import contours, sort_pixels, spatial
from clipflow.picture.rendering.pixel.translate import OPENCL
from clipflow.picture.rendering.raster.blurs import COMPOUND_LEVELS, aperture

_CONVOLVE = OPENCL + """
__kernel void run(__global float4* out, int W, int H, __global const float4* p,
                  __global const float* weights, int cols, int rows, int clip_alpha) {
    int x = get_global_id(0), y = get_global_id(1);
    float4 total = (float4)(0.0f);
    for (int j = 0; j < rows; j++) {
        int row = edge_reflect101(y + j - rows / 2, H) * W;
        for (int i = 0; i < cols; i++)
            total += weights[j * cols + i] * p[row + edge_reflect101(x + i - cols / 2, W)];
    }
    if (clip_alpha) total.w = clamp(total.w, 0.0f, 1.0f);
    out[y * W + x] = total;
}
"""

_ACCUMULATE = """
__kernel void run(__global float4* out, int W, int H, __global const float4* original,
                  __global const float4* blurred, __global const float* knots, int i, int invert) {
    int k = get_global_id(1) * W + get_global_id(0);
    float4 c = original[k];
    float luma = c.w > 0 ? clamp((c.x / c.w - 16.0f) / 219.0f, 0.0f, 1.0f) : 0.0f;
    if (invert) luma = 1.0f - luma;
    float d = luma - knots[i + 1];
    float span = d < 0 ? knots[i + 1] - knots[i] : knots[i + 2] - knots[i + 1];
    float4 value = blurred[k] * max(0.0f, 1.0f - fabs(d) / span);
    out[k] = i ? out[k] + value : value;
}
"""


def supported(op, width: int, height: int) -> bool:
    """Keep wide kernels on OpenCV's running-sum or frequency-domain paths."""
    if spatial.supported(op):
        return True
    if isinstance(op, StyleSample) and op.kind == "pixel_sort":
        return (width if op.axis == "x" else height) <= sort_pixels.MAX_LENGTH
    if isinstance(op, StyleSample) and op.kind in ("cartoon", "edge_glow", "emboss", "find_edges"):
        short_side = min(width, height)
        return op.params["smooth"] * short_side <= 12
    if isinstance(op, SpinBlurSample):
        return bool(op.angle_deg)
    if isinstance(op, BoxBlurSample):
        return 0 < max(op.radius_x_px, op.radius_y_px) <= 32
    if isinstance(op, CameraLensBlurSample):
        return 0 < op.radius_px <= 12
    return isinstance(op, CompoundBlurSample) and isinstance(op.blur_map, str) and 0 < op.max_sigma_px <= 24


def _box(radius: float) -> np.ndarray:
    weights = np.ones(2 * ceil(radius) + 1, np.float32)
    weights[0] = weights[-1] = 1 + radius - ceil(radius)
    return weights / np.float32(1 + 2 * radius)


def filter_layer(card, picture, op):
    """Queue full-size filters, retaining each host table through readback."""
    if spatial.supported(op):
        return spatial.render(card, picture, op)
    if isinstance(op, StyleSample):
        if op.kind == "pixel_sort":
            return sort_pixels.render(card, picture, op)
        return contours.render(card, picture, op)
    w, h = picture.width, picture.height
    code = card._kernel("convolve", lambda: _CONVOLVE)

    def upload(weights):
        card._sent.append(weights)
        return card.queue.write(weights)

    def convolve(source, weights, clip=False):
        rows, cols = weights.shape
        result = card.queue.buffer(w * h * 16)
        args = [result, w, h, source, upload(weights), cols, rows, int(clip)]
        card.queue.run(code, args, (w, h))
        return result

    source = picture.data
    if isinstance(op, CameraLensBlurSample):
        weights = aperture(op.radius_px, op.blades, op.rotation_deg)
        return convolve(source, weights[::-1, ::-1].copy(), True)
    if isinstance(op, BoxBlurSample):
        x, y = _box(op.radius_x_px), _box(op.radius_y_px)
        for _ in range(op.passes):
            if op.radius_x_px:
                source = convolve(source, x[None, :])
            if op.radius_y_px:
                source = convolve(source, y[:, None])
        return source

    # Each pixel interpolates two adjacent levels. Accumulate in place to bound device memory.
    mix = card._kernel("compound", lambda: _ACCUMULATE)
    knots = upload(np.array([-1, *COMPOUND_LEVELS, 2], np.float32))
    result = card.queue.buffer(w * h * 16)
    for i, fraction in enumerate(COMPOUND_LEVELS):
        blurred = source
        if fraction:
            sigma = fraction * op.max_sigma_px
            taps = cv2.getGaussianKernel(2 * ceil(3 * sigma) + 1, sigma, cv2.CV_32F)
            blurred = convolve(convolve(source, taps.T), taps, True)
        args = [result, w, h, source, blurred, knots, i, int(op.blur_map == "inverted_luma")]
        card.queue.run(mix, args, (w, h))
    return result
