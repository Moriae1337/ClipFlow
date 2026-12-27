"""Run effect stacks on a graphics card, or on the processor when there is none.

`CLIPFLOW_EFFECTS` selects `auto`, `gpu`, `cpu` or `off` (the OpenCV renderer).
`CLIPFLOW_EFFECTS_GPU` picks a card by number or by part of its name.
"""

import ast
import ctypes
import logging
import operator
import os
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from typing import Any, Callable, Optional

import cv2
import numpy as np

from clipflow.core.contracts.effects.blur import DirectionalBlurSample, SpinBlurSample, ZoomBlurSample
from clipflow.core.contracts.effects.effect_stack import ApplyNode, GraphSample, sample_leaf
from clipflow.core.contracts.effects.lights import RaySample
from clipflow.picture.rendering.pixel import filters, spatial
from clipflow.picture.rendering.pixel.builtin_effects import AVERAGE, Call, is_identity, translate_sample
from clipflow.picture.rendering.pixel.opencl import Buffer, OpenCLError, Queue, choose
from clipflow.picture.rendering.pixel.translate import NUMBA, OPENCL, kernel, spin_kernel
from clipflow.picture.rendering.raster.blend import BlendSpace, encode_rgb, straight_rgb
from clipflow.picture.rendering.raster.blurs import spin_matrices
from clipflow.picture.rendering.raster.rows import by_rows, compiled_rows

logger = logging.getLogger(__name__)

_TABLE = """
__kernel void run(__global float4* out, int W, int H, __global const float4* p, int w,
                  __global const int* first, __global const float* weights, int taps, int down) {
    int x = get_global_id(0), y = get_global_id(1), i = down ? y : x;
    float4 total = (float4)(0.0f);
    for (int k = 0; k < taps; k++)
        total += weights[i * taps + k] * (down ? p[(first[i] + k) * w + x] : p[y * w + first[i] + k]);
    out[y * W + x] = total;
}
"""
_PACK = """
__kernel void run(__global uchar* out, int W, int H, __global const float4* p) {
    int x = 2 * get_global_id(0), y = 2 * get_global_id(1);
    float2 chroma = (float2)(0.0f);
    for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) {
        float4 c = p[(y + j) * W + x + i];
        c.xyz += (1.0f - c.w) * (float3)(16.0f, 128.0f, 128.0f);
        out[(y + j) * W + x + i] = convert_uchar_sat_rte(c.x);
        chroma += c.yz;
    }
    int at = W * H + (y / 2) * (W / 2) + x / 2;
    out[at] = convert_uchar_sat_rte(chroma.x * 0.25f);
    out[at + (W / 2) * (H / 2)] = convert_uchar_sat_rte(chroma.y * 0.25f);
}
"""
_PACK_PYTHON = '''
import numpy as np
from numba import njit
F = np.float32

@njit(nogil=True, error_model="numpy")
def byte(v):
    v = np.rint(v)
    return np.uint8(v if 0 < v < 255 else (0 if not v > 0 else 255))

@njit(nogil=True, error_model="numpy")
def run(top, end, out, W, H, p):
    plane = (W // 2) * (H // 2)
    for row in range(top, end):
        for column in range(W // 2):
            u = v = F(0)
            for j in range(2):
                for i in range(2):
                    at = (2 * row + j) * W + 2 * column + i
                    rest = F(1) - p[4 * at + 3]
                    out[at] = byte(p[4 * at] + rest * F(16))
                    u += p[4 * at + 1] + rest * F(128)
                    v += p[4 * at + 2] + rest * F(128)
            at = W * H + row * (W // 2) + column
            out[at], out[at + plane] = byte(u * F(0.25)), byte(v * F(0.25))
'''

# An adjustment layer reads the RGB24 picture below it and mixes its result back by opacity and mask.
_TAKE_RGB = OPENCL + """
__kernel void run(__global float4* out, int W, int H, __global const uchar* p) {
    int i = get_global_id(1) * W + get_global_id(0);
    out[i] = to_yuva(p[3 * i] / 255.0f, p[3 * i + 1] / 255.0f, p[3 * i + 2] / 255.0f, 1.0f);
}
"""
_MIX_RGB = OPENCL + """
__kernel void run(__global uchar* out, int W, int H, __global const float4* p, __global const uchar* base,
                  float opacity, int masked, __global const float* mask) {
    int i = get_global_id(1) * W + get_global_id(0);
    float weight = masked ? opacity * mask[i] : opacity;
    float4 c = p[i];  // Sharpening may overshoot white. Opacity applies before the result is clipped.
    float y = (c.x - 16.0f * c.w) / 219.0f;
    float r = y + (c.z - 128.0f * c.w) * (2.0f * (1.0f - KR) / 224.0f), b = y + (c.y - 128.0f * c.w) * (2.0f * (1.0f - KB) / 224.0f);
    float3 above = (float3)(r, (y - KR * r - KB * b) / (1.0f - KR - KB), b);
    float3 below = (float3)(base[3 * i], base[3 * i + 1], base[3 * i + 2]) / 255.0f;
    float3 v = (below + (above - below) * weight) * 255.0f;
    out[3 * i] = convert_uchar_sat_rte(v.x);
    out[3 * i + 1] = convert_uchar_sat_rte(v.y);
    out[3 * i + 2] = convert_uchar_sat_rte(v.z);
}
"""
# A title or video layer brings straight RGBA bytes, centered on the canvas, and leaves in the same form.
_TAKE_RGBA = OPENCL + """
__kernel void run(__global float4* out, int W, int H, __global const uchar4* p, int w, int h, int left, int above,
                  int masked, __global const float* mask) {
    int x = get_global_id(0), y = get_global_id(1), i = y * W + x;
    x -= left; y -= above;
    if (x < 0 || y < 0 || x >= w || y >= h) { out[i] = (float4)(0.0f); return; }
    float4 c = convert_float4(p[y * w + x]) / 255.0f;
    out[i] = to_yuva(c.x, c.y, c.z, masked ? c.w * mask[i] : c.w);
}
"""
_GIVE_RGBA = OPENCL + """
__kernel void run(__global uchar4* out, int W, int H, __global const float4* p) {
    int i = get_global_id(1) * W + get_global_id(0);
    out[i] = convert_uchar4_sat_rte(to_rgb(p[i]) * 255.0f);
}
"""
_TAKE_RGB_PYTHON = NUMBA + '''
@njit(nogil=True, error_model="numpy")
def run(top, end, out, W, H, p):
    for i in range(top * W, end * W):
        r, g, b = F(p[3 * i]) / F(255), F(p[3 * i + 1]) / F(255), F(p[3 * i + 2]) / F(255)
        out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3] = to_yuva(r, g, b, F(1))
'''
_MIX_RGB_PYTHON = NUMBA + '''
@njit(nogil=True, error_model="numpy")
def run(top, end, out, W, H, p, base, opacity, masked, mask):
    for i in range(top * W, end * W):
        weight = opacity * mask[i] if masked else opacity
        a = p[4 * i + 3]
        y = (p[4 * i] - F(16) * a) / F(219)
        r = y + (p[4 * i + 2] - F(128) * a) * (F(2) * (F(1) - KR) / F(224))
        b = y + (p[4 * i + 1] - F(128) * a) * (F(2) * (F(1) - KB) / F(224))
        g = (y - KR * r - KB * b) / (F(1) - KR - KB)
        for j, v in ((0, r), (1, g), (2, b)):
            below = F(base[3 * i + j]) / F(255)
            v = below + (v - below) * weight
            out[3 * i + j] = np.uint8(min(max(v, F(0)), F(1)) * F(255) + F(0.5))
'''

_TAKE_RGBA_PYTHON = NUMBA + '''
@njit(nogil=True, error_model="numpy")
def run(top, end, out, W, H, p, w, h, left, above, masked, mask):
    for y in range(top, end):
        for x in range(W):
            i, row, column = y * W + x, y - above, x - left
            if row < 0 or column < 0 or row >= h or column >= w:
                out[4 * i] = out[4 * i + 1] = out[4 * i + 2] = out[4 * i + 3] = F(0)
                continue
            k = 4 * (row * w + column)
            a = F(p[k + 3]) / F(255)
            if masked: a *= mask[i]
            out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3] = to_yuva(
                F(p[k]) / F(255), F(p[k + 1]) / F(255), F(p[k + 2]) / F(255), a)
'''
_GIVE_RGBA_PYTHON = NUMBA + '''
@njit(nogil=True, error_model="numpy")
def run(top, end, out, W, H, p):
    for i in range(top * W, end * W):
        for j, v in enumerate(to_rgb(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3])):
            out[4 * i + j] = np.uint8(min(max(v, F(0)), F(1)) * F(255) + F(0.5))
'''


@dataclass
class Picture:
    """A picture in backend memory: `i420` bytes, premultiplied `yuva` or straight `rgba` floats."""

    data: Any
    width: int
    height: int
    kind: str


# A halo has no fine detail, so its Gaussian runs on a picture this many times smaller than its own width.
COMPACT_SIGMA = 6


def unpack_i420(raw: np.ndarray, width: int, height: int) -> np.ndarray:
    """Replicate chroma and attach opaque alpha without changing YUV code values."""
    chroma = (cv2.resize(plane, (width, height), interpolation=cv2.INTER_NEAREST)
              for plane in raw[height:].reshape(2, height // 2, width // 2))
    return cv2.merge([raw[:height], *chroma, np.ones((height, width), np.uint8)]).astype(np.float32)


def _unpack_for_effects(raw: np.ndarray, width: int, height: int) -> np.ndarray:
    """Expand a packed frame without allocating full-size intermediate byte planes."""
    if raw.shape != (height * 3 // 2, width) or not (kernels := compiled_rows(raw)):
        return unpack_i420(raw, width, height)
    u, v = raw[height:].reshape(2, height // 2, width // 2)
    out = np.empty((height, width, 4), np.float32)

    def expand(s):
        rows = slice(s.start * 2, s.stop * 2)
        kernels.unpack(raw[rows], u[s], v[s], out[rows])

    by_rows(expand, height // 2)
    return out


def _gaussian(sigma: float) -> int:
    return round(sigma * 8 + 1) | 1


@lru_cache(maxsize=64)
def _blur_tables(size: int, sigma: float, *, compact: bool) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Sample OpenCV's own area reduction and Gaussian on one axis as short weight lists."""
    count = max(1, round(size * COMPACT_SIGMA / sigma)) if compact else size
    steps = [cv2.resize(np.eye(size, dtype=np.float32), (size, count), interpolation=cv2.INTER_AREA)] if count != size else []
    inner = sigma * count / size
    if inner > 0.05:
        steps.append(cv2.GaussianBlur(np.eye(count, dtype=np.float32), (1, _gaussian(inner)), 1e-6, sigmaY=inner))
    tables = []
    for matrix in steps:
        used = np.abs(matrix) > 1e-9
        first = used.argmax(axis=1)
        last = matrix.shape[1] - used[:, ::-1].argmax(axis=1)
        taps = int((last - first).max())
        first = np.minimum(first, matrix.shape[1] - taps).astype(np.int32)
        weights = np.take_along_axis(matrix, first[:, None] + np.arange(taps), axis=1)
        tables.append((first, weights.astype(np.float32)))
    return tuple(tables)


_SPIN_EXPAND_POSES = 16


@lru_cache(maxsize=1)
def _subpixel_affine() -> bool:
    """Detect OpenCV builds that preserve shifts smaller than half a 1/32-pixel step."""
    step = np.zeros((4, 4, 4), np.float32)
    step[:, 1:] = 1
    shift = np.array([[1, 0, -0.01], [0, 1, 0]], np.float64)
    return bool(cv2.warpAffine(step, shift, (4, 4), borderMode=cv2.BORDER_REFLECT_101)[1, 0, 0])


@lru_cache(maxsize=2)
def _spin_offsets(w: int, h: int, op: SpinBlurSample) -> np.ndarray:
    """Split inverse affine coordinates into column and row terms as in warpAffine."""
    poses = spin_matrices(w, h, op.angle_deg, op.center_x, op.center_y)
    matrices = np.array([cv2.invertAffineTransform(matrix) for matrix in poses])
    cols = matrices[:, :, 0, None] * np.arange(w)
    rows = matrices[:, :, 1, None] * np.arange(h) + matrices[:, :, 2, None]
    # Short arcs have too few poses to average away subpixel rounding errors.
    if len(matrices) < _SPIN_EXPAND_POSES and _subpixel_affine():
        cols, rows = cols.astype(np.float32), rows.astype(np.float32)
    else:
        cols = np.rint(cols * 1024).astype(np.int32)
        rows = np.rint(rows * 1024).astype(np.int32) + 16
    return np.ascontiguousarray(np.concatenate((cols, rows), axis=2).transpose(0, 2, 1))


class GraphicsCard:
    """Queue every pass of a frame at once and read back only the final bytes."""

    def __init__(self, device) -> None:
        self.queue, self.name = Queue(device), device.name
        self.lock = self.queue.lock
        self._kernels: dict = {}
        self._tables: dict = {}
        self.fields = spatial.Fields()
        self.packed_fill = None
        self._sent: list[np.ndarray] = []

    def _kernel(self, key, source: Callable[[], str]):
        if key not in self._kernels:
            self._kernels[key] = self.queue.build(source())
        return self._kernels[key]

    def send(self, array: np.ndarray, width: int, height: int, kind: str) -> Picture:
        array = np.ascontiguousarray(array)
        self._sent.append(array)
        return Picture(self.queue.write(array), width, height, kind)

    def run(self, call: Call, name: str, inputs: list[Picture], uniforms: np.ndarray, encode: bool, size) -> Picture:
        kinds = tuple(p.kind for p in inputs)
        key = (id(call.program), name, kinds, call.border, encode)
        code = self._kernel(key, lambda: kernel(call.program, name, kinds, border=call.border, encode=encode, c=True))
        width, height = size
        out = self.queue.buffer(width * height * 16)
        uniforms = uniforms.copy()
        self._sent.append(uniforms)
        arguments = [out, width, height, self.queue.write(uniforms)]
        for picture in inputs:
            arguments += [picture.data, picture.width, picture.height]
        self.queue.run(code, arguments, (width, height))
        return Picture(out, width, height, "yuva" if encode or call.program.channels == 4 else "rgba")

    def spin(self, picture: Picture, op: SpinBlurSample) -> Picture:
        """Accumulate all poses in one pass over the output."""
        w, h = picture.width, picture.height
        offsets = _spin_offsets(w, h, op)
        # At 16 or more poses, expanding once beats reading three planes per bilinear tap.
        if len(offsets) >= _SPIN_EXPAND_POSES:
            picture = _as_yuva(self, picture)
        precise = offsets.dtype == np.float32
        code = self._kernel(("spin", picture.kind, precise), lambda: spin_kernel(picture.kind, precise))
        out = self.queue.buffer(w * h * 16)
        self._sent.append(offsets)
        self.queue.run(code, [out, w, h, picture.data, self.queue.write(offsets), len(offsets)], (w, h))
        return Picture(out, w, h, "yuva")

    def _table(self, size: int, sigma: float, compact: bool):
        key = (size, sigma, compact)
        if key not in self._tables:
            if len(self._tables) > 32:
                self._tables.clear()
            steps = _blur_tables(size, sigma, compact=compact)
            self._tables[key] = [(self.queue.write(first), self.queue.write(weights), len(first), weights.shape[1], first, weights)
                                 for first, weights in steps]
        return self._tables[key]

    def blur(self, picture: Picture, sigma: float) -> Picture:
        code = self._kernel("table", lambda: _TABLE)
        compact = sigma > COMPACT_SIGMA
        across, along = self._table(picture.width, sigma, compact), self._table(picture.height, sigma, compact)
        # Shrink both axes before the wide Gaussian, which then runs on a small picture.
        for index in range(max(len(across), len(along))):
            for down, steps in ((0, across), (1, along)):
                if index < len(steps):
                    first, weights, count, taps, *_ = steps[index]
                    width, height = (picture.width, count) if down else (count, picture.height)
                    out = self.queue.buffer(width * height * 16)
                    self.queue.run(code, [out, width, height, picture.data, picture.width, first, weights, taps, down], (width, height))
                    picture = Picture(out, width, height, picture.kind)
        return picture

    def _finish(self, buffer: Buffer, shape, dtype):
        sent, self._sent = self._sent, []
        return self.queue.read(buffer, shape, dtype, sent).wait

    def pack(self, picture: Picture) -> Callable[[], np.ndarray]:
        out = self.queue.buffer(picture.width * picture.height * 3 // 2)
        self.queue.run(self._kernel("pack", lambda: _PACK), [out, picture.width, picture.height, picture.data],
                       (picture.width // 2, picture.height // 2))
        return self._finish(out, (picture.height * 3 // 2, picture.width), np.uint8)

    def layer(self, picture: Picture) -> Callable[[], np.ndarray]:
        return self._finish(picture.data, (picture.height, picture.width, 4), np.float32)

    def take_rgb(self, pixels: np.ndarray, width: int, height: int) -> Picture:
        """Read RGB24 bytes as an opaque `yuva` picture."""
        out = self.queue.buffer(width * height * 16)
        source = self.send(pixels, width, height, "rgb24")
        self.queue.run(self._kernel("take", lambda: _TAKE_RGB), [out, width, height, source.data], (width, height))
        return Picture(out, width, height, "yuva")

    def mix_rgb(self, picture: Picture, base: np.ndarray, opacity: float, coverage) -> Callable[[], np.ndarray]:
        """Mix a `yuva` picture into RGB24 `base` by opacity and optional float32 coverage."""
        width, height = picture.width, picture.height
        out = self.queue.buffer(width * height * 3)
        below = self.send(base, width, height, "rgb24")
        mask = self.send(np.zeros(1, np.float32) if coverage is None else coverage, width, height, "mask")
        arguments = [out, width, height, picture.data, below.data, ctypes.c_float(opacity), int(coverage is not None), mask.data]
        self.queue.run(self._kernel("mix", lambda: _MIX_RGB), arguments, (width, height))
        return self._finish(out, (width * height * 3,), np.uint8)

    def take_rgba(self, pixels: np.ndarray, width: int, height: int, coverage) -> Picture:
        """Center straight RGBA bytes on a transparent `yuva` canvas, cut by optional float32 coverage."""
        h, w = pixels.shape[:2]
        out = self.queue.buffer(width * height * 16)
        source = self.send(pixels, w, h, "rgba32")
        mask = self.send(np.zeros(1, np.float32) if coverage is None else coverage, width, height, "mask")
        arguments = [out, width, height, source.data, w, h, (width - w) // 2, (height - h) // 2,
                     int(coverage is not None), mask.data]
        self.queue.run(self._kernel("take-layer", lambda: _TAKE_RGBA), arguments, (width, height))
        return Picture(out, width, height, "yuva")

    def give_rgba(self, picture: Picture) -> Callable[[], np.ndarray]:
        """Return a `yuva` picture as straight RGBA bytes."""
        width, height = picture.width, picture.height
        out = self.queue.buffer(width * height * 4)
        self.queue.run(self._kernel("give-layer", lambda: _GIVE_RGBA), [out, width, height, picture.data], (width, height))
        return self._finish(out, (height, width, 4), np.uint8)


class Processor:
    """Compile the same passes with Numba and split each picture into bands of rows."""

    name = "processor"

    def __init__(self) -> None:
        self.lock = Lock()  # Guards compilation. Frames of separate shots may otherwise run together.
        self._kernels: dict = {}

    def _kernel(self, key, source: Callable[[], str]):
        with self.lock:
            if key not in self._kernels:
                scope: dict[str, Any] = {}
                exec(compile(source(), "<clipflow effect>", "exec"), scope)  # Generated from checked code only.
                self._kernels[key] = scope["run"]
            return self._kernels[key]

    def send(self, array: np.ndarray, width: int, height: int, kind: str) -> Picture:
        return Picture(np.ascontiguousarray(array).reshape(-1), width, height, kind)

    def run(self, call: Call, name: str, inputs: list[Picture], uniforms: np.ndarray, encode: bool, size) -> Picture:
        kinds = tuple(p.kind for p in inputs)
        key = (id(call.program), name, kinds, call.border, encode)
        code = self._kernel(key, lambda: kernel(call.program, name, kinds, border=call.border, encode=encode, c=False))
        width, height = size
        out = np.empty(width * height * 4, np.float32)
        arguments = [value for p in inputs for value in (p.data, p.width, p.height)]
        by_rows(lambda band: code(band.start, band.stop, out, width, height, uniforms, *arguments), height)
        return Picture(out, width, height, "yuva" if encode or call.program.channels == 4 else "rgba")

    def blur(self, picture: Picture, sigma: float) -> Picture:
        image, (width, height) = picture.data.reshape(picture.height, picture.width, 4), (picture.width, picture.height)
        if sigma > COMPACT_SIGMA:
            size = max(1, round(width * COMPACT_SIGMA / sigma)), max(1, round(height * COMPACT_SIGMA / sigma))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            image = cv2.GaussianBlur(image, (0, 0), sigma * size[0] / width, sigmaY=sigma * size[1] / height)
        elif sigma > 0.05:
            image = cv2.GaussianBlur(image, (0, 0), sigma)
        return Picture(image.reshape(-1), image.shape[1], image.shape[0], picture.kind)

    def pack(self, picture: Picture) -> Callable[[], np.ndarray]:
        code = self._kernel("pack", lambda: _PACK_PYTHON)
        width, height = picture.width, picture.height
        out = np.empty(width * height * 3 // 2, np.uint8)
        by_rows(lambda band: code(band.start, band.stop, out, width, height, picture.data), height // 2)
        return lambda: out.reshape(height * 3 // 2, width)

    def layer(self, picture: Picture) -> Callable[[], np.ndarray]:
        result = picture.data.reshape(picture.height, picture.width, 4)
        return lambda: result

    def take_rgb(self, pixels: np.ndarray, width: int, height: int) -> Picture:
        code = self._kernel("take", lambda: _TAKE_RGB_PYTHON)
        out = np.empty(width * height * 4, np.float32)
        by_rows(lambda band: code(band.start, band.stop, out, width, height, pixels), height)
        return Picture(out, width, height, "yuva")

    def mix_rgb(self, picture: Picture, base: np.ndarray, opacity: float, coverage) -> Callable[[], np.ndarray]:
        code = self._kernel("mix", lambda: _MIX_RGB_PYTHON)
        width, height, masked = picture.width, picture.height, coverage is not None
        mask = np.ascontiguousarray(coverage).reshape(-1) if masked else np.zeros(1, np.float32)
        out = np.empty(width * height * 3, np.uint8)
        by_rows(lambda band: code(band.start, band.stop, out, width, height, picture.data.reshape(-1), base,
                                  np.float32(opacity), masked, mask), height)
        return lambda: out

    def take_rgba(self, pixels: np.ndarray, width: int, height: int, coverage) -> Picture:
        code = self._kernel("take-layer", lambda: _TAKE_RGBA_PYTHON)
        (h, w), masked = pixels.shape[:2], coverage is not None
        mask = np.ascontiguousarray(coverage).reshape(-1) if masked else np.zeros(1, np.float32)
        source, out = np.ascontiguousarray(pixels).reshape(-1), np.empty(width * height * 4, np.float32)
        by_rows(lambda band: code(band.start, band.stop, out, width, height, source, w, h, (width - w) // 2, (height - h) // 2,
                                  masked, mask), height)
        return Picture(out, width, height, "yuva")

    def give_rgba(self, picture: Picture) -> Callable[[], np.ndarray]:
        code = self._kernel("give-layer", lambda: _GIVE_RGBA_PYTHON)
        width, height = picture.width, picture.height
        out = np.empty(width * height * 4, np.uint8)
        by_rows(lambda band: code(band.start, band.stop, out, width, height, picture.data.reshape(-1)), height)
        return lambda: out.reshape(height, width, 4)


_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
               ast.Mod: operator.mod, ast.Pow: operator.pow}


def _radius(node: ast.expr, values: dict[str, float]) -> float:
    """Evaluate a blur radius from controls and plain arithmetic."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.BinOp):
        return float(_ARITHMETIC[type(node.op)](_radius(node.left, values), _radius(node.right, values)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_radius(node.operand, values)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max"):
        return {"min": min, "max": max}[node.func.id](*(_radius(arg, values) for arg in node.args))
    raise ValueError("Use controls, numbers, arithmetic, min and max for a blur radius.")


def apply_call(backend, call: Call, source: Picture, time: float, frame: int, *, encode: bool = True) -> Picture:
    """Run every pass of one effect on `source`. `encode` mixes and stores RGB results as native YUVA."""
    program, size = call.program, (source.width, source.height)
    values = program.values(call.params)
    uniforms = np.array([time, frame, call.mix, *values.values()], np.float32)
    pictures = {"src": source}
    known = dict(values, width=source.width, height=source.height, time=time, frame=frame, pi=np.pi)
    for step in program.steps:
        if step.amount is not None:
            sigma = min(0.25, max(0.0, _radius(step.amount, known))) * min(size)
            pictures[step.output] = backend.blur(pictures[step.images[0]], sigma)
            continue
        last = not step.output
        inputs = [pictures[name] for name in step.images]
        finish = encode and last and program.channels == 3
        if finish and inputs[0] is not source:
            raise ValueError("The returned pass must take src first.")
        pictures[step.output] = backend.run(call, step.function, inputs, uniforms, finish, size)
    return pictures[""]


@lru_cache(maxsize=4)
def _open(mode: str, card: str):
    if mode == "off":
        return None
    if mode in ("auto", "gpu"):
        device = choose(card)
        try:
            if device is not None:
                backend = GraphicsCard(device)
                logger.info("Effects run on %s.", device.name)
                return backend
        except OpenCLError as error:
            logger.warning("%s Effects run on the processor.", error)
    try:
        import numba  # noqa: F401
    except ImportError:
        return None
    return Processor()


# On a processor OpenCV averages many shifted copies of a picture faster than one long loop per pixel. Adjustment
# layers still use the loop, because their pixels would need converting to RGB and back for OpenCV.
OPENCV_FASTER = (DirectionalBlurSample, ZoomBlurSample, RaySample)
_failed: set[str] = set()


def backend():
    """Return the engine for this process, or `None` for the OpenCV renderer."""
    mode = os.environ.get("CLIPFLOW_EFFECTS", "auto").strip().lower() or "auto"
    if mode not in ("auto", "gpu", "cpu", "off"):
        raise ValueError("CLIPFLOW_EFFECTS must be auto, gpu, cpu or off.")
    found = _open(mode, os.environ.get("CLIPFLOW_EFFECTS_GPU", ""))
    return _open("cpu", "") if isinstance(found, GraphicsCard) and found.name in _failed else found


def _sequence(samples, width, height):
    """Run linear graphs as stacks. Merges still need the graph evaluator."""
    for sample in samples:
        if isinstance(sample, GraphSample) and all(isinstance(node, ApplyNode) for node in sample.graph.nodes):
            nodes = sample.graph.resolved_nodes(sample.progress, sample.transform_progress, frame_count=sample.frame_count)
            for node in nodes:
                yield sample_leaf(node.effect, sample.progress, width, height, sample.transform_progress, sample.frame_count)
        else:
            yield sample


def _passes(engine, stack, width: int, height: int, frame: int, frame_count: int, start: int, end: int, slow=()) -> list:
    """Sample a stack for every shutter pose, with `None` beside each effect that OpenCV should run.

    Args:
        slow: Effects that a processor should leave to OpenCV.
    """
    passes = []
    for pose in stack.motion_blur.sample_frames(frame - start, frame_count=end - start):
        samples = stack.sample(frame / frame_count, width=width, height=height,
                               transform_progress=(start + pose) / frame_count, frame_count=frame_count)
        calls = []
        for op in _sequence(samples, width, height):
            if is_identity(op):
                continue
            if isinstance(engine, GraphicsCard) and filters.supported(op, width, height):
                call = op
            elif isinstance(engine, Processor) and isinstance(op, slow):
                call = None
            else:
                call = translate_sample(op, width, height)
            calls.append((op, call))
        passes.append(calls)
    return passes


def adjusts(stack, width: int, height: int, frame: int, frame_count: int) -> bool:
    """Tell whether `adjust_rgb24` and `style_rgba` are worth using for this frame of a layer."""
    engine = backend()
    if engine is None:
        return False
    passes = _passes(engine, stack, width, height, frame, frame_count, 0, frame_count)
    return not any(passes) or any(call is not None for calls in passes for _, call in calls)


def adjust_rgb24(
    data: bytes, base: bytes, width: int, height: int, stack, frame: int, frame_count: int, *,
    fallback: Callable[[np.ndarray, Any], np.ndarray], opacity: float = 1.0, coverage: Optional[np.ndarray] = None,
) -> bytes:
    """Apply an adjustment layer's effects to `data` and mix the result into `base`.

    Args:
        data: RGB24 picture below the layer, already graded by it.
        base: The same picture before that grade.
        coverage: Canvas-sized float32 mask.
    """
    pixels, below = np.frombuffer(data, np.uint8), np.frombuffer(base, np.uint8)

    def work(engine, passes):
        picture = _effects(engine, engine.take_rgb(pixels, width, height), passes, frame, frame_count, fallback)
        return engine.mix_rgb(picture, below, opacity, coverage)

    return _finished(work, stack, width, height, frame, frame_count).tobytes()


def style_rgba(
    pixels: np.ndarray, width: int, height: int, stack, frame: int, frame_count: int, *,
    fallback: Callable[[np.ndarray, Any], np.ndarray], coverage: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply a layer's effects to straight RGBA bytes centered on the canvas.

    Args:
        coverage: Canvas-sized float32 mask that cuts the layer before its effects.

    Returns:
        Straight RGBA bytes of the whole canvas.
    """
    def work(engine, passes):
        picture = engine.take_rgba(pixels, width, height, coverage)
        return engine.give_rgba(_effects(engine, picture, passes, frame, frame_count, fallback))

    return _finished(work, stack, width, height, frame, frame_count)


def _effects(engine, picture: Picture, passes, frame: int, frame_count: int, fallback) -> Picture:
    result = _styled(engine, picture, None, passes, frame, frame_count, fallback)
    return engine.send(result, picture.width, picture.height, "yuva") if isinstance(result, np.ndarray) else result


def _finished(work, stack, width: int, height: int, frame: int, frame_count: int) -> np.ndarray:
    """Queue `work(engine, passes)` and wait for it, starting again on the processor when the card fails."""
    engine = backend()
    # Prepared before taking the lock, so frames rendered in parallel do not wait for each other here.
    passes = _passes(engine, stack, width, height, frame, frame_count, 0, frame_count)
    try:
        if isinstance(engine, GraphicsCard):
            with engine.lock:
                wait = work(engine, passes)
        else:
            wait = work(engine, passes)
        return wait()
    except OpenCLError as error:
        logger.warning("%s Effects continue on the processor.", error)
        _failed.add(engine.name)
        return _finished(work, stack, width, height, frame, frame_count)


def render_picture(
    source: np.ndarray, width: int, height: int, stack, frame: int, frame_count: int, *,
    fallback: Callable[[np.ndarray, Any], np.ndarray], as_layer: bool = False,
    segment: Optional[tuple[int, int]] = None,
) -> Optional[Callable[[], np.ndarray]]:
    """Apply a stack to one picture and return a function that waits for the result.

    Args:
        source: Packed I420 bytes or a premultiplied float YUVA layer.
        fallback: Applies one unsupported sample to a premultiplied float layer.
        as_layer: Return float YUVA for a transition instead of packed I420.
        segment: Shutter boundaries on the effect clock, defaulting to its whole length.

    Returns:
        `None` when the OpenCV renderer should take the frame.
    """
    engine = backend()
    if engine is None or width % 2 or height % 2:
        return None
    start, end = segment or (0, frame_count)
    passes = _passes(engine, stack, width, height, frame, frame_count, start, end, OPENCV_FASTER)
    # Sending float layers to a card only to pack them costs more than it saves. Memory is shared with Numba.
    supported = any(call is not None for calls in passes for _, call in calls)
    if not supported:
        if as_layer:
            return None
        if isinstance(engine, GraphicsCard):
            if len(passes) != 1 or not passes[0]:
                return None
            engine = _open("cpu", "")
            if engine is None:
                return None
    try:
        if isinstance(engine, GraphicsCard):
            with engine.lock:
                return _render(engine, source, width, height, passes, frame, frame_count, fallback, as_layer)
        return _render(engine, source, width, height, passes, frame, frame_count, fallback, as_layer)
    except OpenCLError as error:
        # Drivers may run out of memory or reset. Finish the edit on the processor instead of failing it.
        logger.warning("%s Effects continue on the processor.", error)
        _failed.add(engine.name)
        return render_picture(source, width, height, stack, frame, frame_count, fallback=fallback,
                              as_layer=as_layer, segment=segment)


def apply_pixel_code(layer: np.ndarray, op, space: BlendSpace, *, time: float, frame: int) -> np.ndarray:
    """Apply an agent-written effect to one premultiplied float layer in ordinary memory."""
    engine = backend() or _open("cpu", "")
    if engine is None:
        raise RuntimeError("pixel_code needs a graphics card with OpenCL, or Numba.")
    height, width = layer.shape[:2]
    call = translate_sample(op, width, height)
    alpha = layer[..., 3:]
    native = space == "bt601"
    source = layer if native else np.concatenate((straight_rgb(layer, space), alpha), axis=2)

    def work():
        return engine.layer(apply_call(engine, call, engine.send(source, width, height, "yuva" if native else "rgba"),
                                       time, frame, encode=native))

    try:
        if isinstance(engine, GraphicsCard):
            with engine.lock:
                wait = work()
        else:
            wait = work()
        result = wait()
    except OpenCLError as error:
        logger.warning("%s Effects continue on the processor.", error)
        _failed.add(engine.name)
        return apply_pixel_code(layer, op, space, time=time, frame=frame)
    if native:
        return result
    base = source[..., :3]
    mixed = base + (np.clip(np.nan_to_num(result[..., :3]), 0, 1) - base) * np.float32(op.mix)
    return np.concatenate((encode_rgb(mixed, space) * alpha, alpha), axis=2)


def _as_yuva(engine, picture: Picture) -> Picture:
    """Expand packed I420 using the full-opacity pass before filtering or output."""
    if picture.kind != "i420":
        return picture
    opaque = translate_sample(1.0, picture.width, picture.height)
    assert opaque is not None
    return apply_call(engine, opaque, picture, 0.0, 0)


def _render(engine, source, width, height, passes, frame, frame_count, fallback, as_layer):
    kind = "i420" if source.dtype == np.uint8 else "yuva"
    # A single fill on opaque I420 is independent of source pixels. Keep one packed result.
    fill = None
    if isinstance(engine, GraphicsCard) and kind == "i420" and not as_layer and len(passes) == len(passes[0]) == 1:
        call = passes[0][0][1]
        if spatial.fills_frame(call):
            fill = width, height, call
            cached = engine.packed_fill
            if cached is not None and cached[0] == fill:
                return cached[1].copy
    total = _styled(engine, engine.send(source, width, height, kind), source, passes, frame, frame_count, fallback)
    if isinstance(total, np.ndarray):
        if as_layer:
            return lambda: total
        total = engine.send(total, width, height, "yuva")
    total = _as_yuva(engine, total)
    wait = engine.layer(total) if as_layer else engine.pack(total)
    if fill is None:
        return wait

    def finish_fill():
        pixels = wait()
        with engine.lock:
            engine.packed_fill = fill, pixels
        return pixels.copy()

    return finish_fill


def _styled(engine, original: Picture, source: Optional[np.ndarray], passes, frame, frame_count, fallback):
    """Run every pass and average the shutter poses.

    Args:
        source: The I420 bytes behind `original`, when it has that kind.

    Returns:
        A picture, or a float layer when a single pose ended with an OpenCV effect.
    """
    width, height = original.width, original.height
    total = None
    for number, calls in enumerate(passes, 1):
        picture, layer = original, None  # `layer` holds float pixels between unsupported effects.
        for op, call in calls:
            if call is None:
                if layer is None and picture.kind == "i420":
                    assert source is not None
                    layer = _unpack_for_effects(source, width, height)
                elif layer is None:
                    layer = engine.layer(picture)()
                layer = fallback(layer, op)
                continue
            if layer is not None:
                picture, layer = engine.send(layer, width, height, "yuva"), None
            if isinstance(call, Call):
                picture = apply_call(engine, call, picture, frame / frame_count, frame)
            elif isinstance(call, SpinBlurSample):
                picture = engine.spin(picture, call)
            else:
                picture = _as_yuva(engine, picture)
                picture = Picture(filters.filter_layer(engine, picture, call), width, height, "yuva")
        if len(passes) == 1 and layer is not None:
            return layer
        if layer is not None:
            picture = engine.send(layer, width, height, "yuva")
        # Average shutter poses one by one, so memory does not grow with their number.
        total = picture if total is None else _average(engine, total, picture, 1 / number)
    return total


def _average(engine, total: Picture, picture: Picture, share: float) -> Picture:
    call = Call(AVERAGE, {"share": share})
    uniforms = np.array([0, 0, 1, share], np.float32)
    return engine.run(call, "join", [total, picture], uniforms, False, (total.width, total.height))
