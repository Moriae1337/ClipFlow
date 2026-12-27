"""Smooth and paint signed or unsigned Sobel contours in device memory."""

from ctypes import c_float
from math import cos, radians, sin

import cv2
import numpy as np

from clipflow.picture.rendering.pixel.translate import OPENCL
from clipflow.picture.rendering.raster.blend import color_coefficients, hex_color
from clipflow.picture.rendering.raster.blurs import reduced_size

_, _KG, _, _RED, _BLUE = color_coefficients("bt601")

# Correct approximate GPU division before quantization can amplify a one-ulp error.
COLOR = OPENCL + f"""
#pragma OPENCL FP_CONTRACT OFF
#define KG {_KG:.9g}f
#define RED_SCALE {_RED:.9g}f
#define BLUE_SCALE {_BLUE:.9g}f
""" + """
static float divide(float a, float b) {
    float q = a / b;
    return q + fma(-q, b, a) / b;
}
static float3 decode(float4 c) {
    if (c.w <= 0.0f) return (float3)(0);
    float3 v = c.xyz / c.w;
    v += fma(-v, (float3)(c.w), c.xyz) / c.w;
    float y = divide(v.x - 16.0f, 219.0f);
    float r = y + (v.z - 128.0f) * RED_SCALE;
    float b = y + (v.y - 128.0f) * BLUE_SCALE;
    float g = divide(y - KR * r - KB * b, KG);
    return clamp((float3)(r, g, b), 0.0f, 1.0f);
}
static float4 encode(float3 c, float a) {
    float y = KR * c.x + KG * c.y + KB * c.z;
    return (float4)(16.0f + 219.0f*y, 128.0f + divide(112.0f*(c.z-y), 1.0f-KB),
                    128.0f + divide(112.0f*(c.x-y), 1.0f-KR), 1.0f) * a;
}
"""

_DECODE = COLOR + """
__kernel void run(__global float4* out, int W, int H, __global const float4* p) {
    int i = get_global_id(1) * W + get_global_id(0);
    out[i] = (float4)(decode(p[i]) * p[i].w, p[i].w);
}
"""

# Follow OpenCV's row and column accumulation order before palette rounding.
_BLUR = OPENCL + """
__kernel void run(__global Pixel* out, int W, int H, __global const Pixel* p,
                  __constant const float* k, int r, int vertical) {
    int x = get_global_id(0), y = get_global_id(1), i = y * W + x;
    Pixel sum = (Pixel)(0);
    if (!vertical && r <= 2) {
        Pixel pair = p[y * W + edge_reflect101(x-1, W)] + p[y * W + edge_reflect101(x+1, W)];
        sum = fma(p[i], (Pixel)(k[r]), pair * k[r+1]);
        if (r == 2) {
            pair = p[y * W + edge_reflect101(x-2, W)] + p[y * W + edge_reflect101(x+2, W)];
            sum = fma(pair, (Pixel)(k[r+2]), sum);
        }
    } else if (!vertical) {
        for (int j = -r; j <= r; ++j)
            sum = fma(p[y * W + edge_reflect101(x + j, W)], (Pixel)(k[r+j]), sum);
    } else {
        sum = p[i] * k[r];
        for (int j = 1; j <= r; ++j) {
            Pixel pair = p[edge_reflect101(y - j, H) * W + x] + p[edge_reflect101(y + j, H) * W + x];
            sum = fma(pair, (Pixel)(k[r+j]), sum);
        }
#ifdef COLOR
        float3 rgb = sum.w > 0 ? sum.xyz / sum.w : (float3)(0);
        if (sum.w > 0) rgb += fma(-rgb, (float3)(sum.w), sum.xyz) / sum.w;
        sum = (float4)(rgb, f_luma(rgb.x, rgb.y, rgb.z));
#endif
    }
    out[i] = sum;
}
"""

_COLOR_BLUR = "#define COLOR\n#define Pixel float4\n" + _BLUR
_HALO_BLUR = "#define Pixel float\n" + _BLUR

_SOBEL = COLOR + """
static float2 gradient(__global const float4* p, int W, int H) {
    int x = get_global_id(0), y = get_global_id(1);
    int l = max(0, x-1), r = min(W-1, x+1), t = max(0, y-1)*W, b = min(H-1, y+1)*W;
    float tl = p[t+l].w, tr = p[t+r].w, bl = p[b+l].w, br = p[b+r].w;
    float dx = (tr-tl) + 2.0f*(p[y*W+r].w - p[y*W+l].w) + (br-bl);
    float dy = (bl + 2.0f*p[b+x].w + br) - (tl + 2.0f*p[t+x].w + tr);
    return (float2)(dx, dy) * 0.25f;
}
static float strength(__global const float4* p, int W, int H, float threshold, float gain) {
    float2 g = gradient(p, W, H);
    return clamp((hypot(g.x, g.y) - threshold)*gain, 0.0f, 1.0f);
}
"""

_RELIEF = _SOBEL + """
__kernel void run(__global float4* out, int W, int H, __global const float4* p, __global const float4* src,
                  float dx, float dy, float depth, float color) {
    int i = get_global_id(1) * W + get_global_id(0);
    float relief = dot(gradient(p, W, H), (float2)(dx, dy)) * depth;
    float3 c = 0.5f + (decode(src[i]) - 0.5f) * color + relief;
    out[i] = encode(clamp(c, 0.0f, 1.0f), src[i].w);
}
"""

_EDGES = _SOBEL + """
__kernel void run(__global float4* out, int W, int H, __global const float4* p, __global const float4* src,
                  float threshold, float gain, int invert) {
    int i = get_global_id(1) * W + get_global_id(0);
    float edge = strength(p, W, H, threshold, gain);
    out[i] = encode((float3)(invert ? 1.0f - edge : edge), src[i].w);
}
"""

_CARTOON = _SOBEL + """
__kernel void run(__global float4* out, int W, int H, __global const float4* p, __global const float4* src,
                  float threshold, float gain, float levels, float ink, float red, float green, float blue) {
    int i = get_global_id(1) * W + get_global_id(0);
    float edge = strength(p, W, H, threshold, gain);
    float3 flat = rint(p[i].xyz * levels) / levels;
    float3 c = flat + ((float3)(red, green, blue) - flat) * edge * ink;
    out[i] = encode(c, src[i].w);
}
"""

_EMIT = _SOBEL + """
__kernel void run(__global float* out, int W, int H, __global const float4* p, __global const float4* src,
                  float threshold, float gain, __global int* active) {
    int i = get_global_id(1) * W + get_global_id(0);
    float emission = strength(p, W, H, threshold, gain) * src[i].w;
    out[i] = emission;
    if (emission > 0) atomic_or(active, 1);
}
"""

# Measure each overlap in integer units of the destination grid, as for INTER_AREA.
_REDUCE = """
__kernel void run(__global float* out, int W, int H, __global const float* p, int w, int h) {
    int x = get_global_id(0), y = get_global_id(1);
    int l = x*w, r = l+w, t = y*h, b = t+h;
    float total = 0;
    for (int j = t/H; j*H < b; ++j) {
        float wy = (float)(min(b, (j+1)*H) - max(t, j*H)) / h;
        float row = 0;
        for (int i = l/W; i*W < r; ++i) {
            float wx = (float)(min(r, (i+1)*W) - max(l, i*W)) / w;
            row += p[j*w+i] * wx;
        }
        total += row * wy;
    }
    out[y*W+x] = total;
}
"""

_GLOW = COLOR + """
static float expand(__global const float* p, int w, int h, int W, int H) {
    float x = ((float)get_global_id(0) + 0.5f) * w / W - 0.5f;
    float y = ((float)get_global_id(1) + 0.5f) * h / H - 0.5f;
    int l = max(0, (int)x), r = min(w-1, l+1), t = max(0, (int)y), b = min(h-1, t+1);
    float u = fmax(0.0f, x-l), v = fmax(0.0f, y-t);
    return mix(mix(p[t*w+l], p[t*w+r], u), mix(p[b*w+l], p[b*w+r], u), v);
}
__kernel void run(__global float4* out, int W, int H, __global const float4* src, __global const float* edge,
                  __global const float* halo, int w, int h, __global const int* active, float intensity,
                  float red, float green, float blue) {
    int i = get_global_id(1) * W + get_global_id(0);
    if (!active[0]) { out[i] = src[i]; return; }
    float glow = w == W && h == H ? halo[i] : expand(halo, w, h, W, H);
    float light = -expm1(-(0.5f * edge[i] + glow) * intensity);
    float3 c = decode(src[i]);
    c += (1.0f - c) * light * (float3)(red, green, blue);
    out[i] = encode(c, src[i].w);
}
"""


def render(card, picture, op):
    """Queue a coverage-normalized color blur and either ink or a scalar halo."""
    w, h = picture.width, picture.height
    p = op.params
    if op.kind == "edge_glow" and not p["intensity"]:
        return picture.data

    def upload(values):
        card._sent.append(values)
        return card.queue.write(values)

    def run(source, *args, channels=4, size=(w, h)):
        # Keep pool sizes fixed when the radius is animated.
        output = card.queue.buffer(w * h * channels * 4)
        kernel = card._kernel(source, lambda: source)
        card.queue.run(kernel, [output, *size, *args], size)
        return output

    def blur(image, sigma, size, color):
        code = _COLOR_BLUR if color else _HALO_BLUR
        channels = 4 if color else 1
        previous = None
        for vertical, (small, full) in enumerate(zip(size, (w, h))):
            inner = sigma if small == full else sigma * small / full
            taps = round(inner * 8 + 1) | 1
            if taps == 1 and not vertical:
                continue
            if inner != previous:
                weights = upload(cv2.getGaussianKernel(taps, inner, cv2.CV_32F))
                previous = inner
            image = run(code, image, weights, taps // 2, vertical, channels=channels, size=size)
        return image

    src = picture.data
    soft = blur(run(_DECODE, src), p["smooth"] * min(w, h), (w, h), True)
    if op.kind == "emboss":
        angle = radians(p["angle_deg"] % 360)
        args = cos(angle), sin(angle), p["depth"], p["color_mix"]
        return run(_RELIEF, soft, src, *map(c_float, args))
    edges = soft, src, c_float(p["threshold"]), c_float(p["gain"])
    if op.kind == "find_edges":
        return run(_EDGES, *edges, int(op.invert))
    tint = tuple(map(c_float, hex_color(op.tint)))
    if op.kind == "cartoon":
        return run(_CARTOON, *edges, c_float(round(p["levels"]) - 1), c_float(p["ink"]), *tint)

    # Preserve the original encoding if no contour emits, without a host readback.
    active = upload(np.zeros(1, np.int32))
    emission = run(_EMIT, *edges, active, channels=1)
    sigma = p["radius"] * min(w, h)
    size, halo = (w, h), emission
    if sigma > 12:
        size = reduced_size(w, h, sigma)
        halo = run(_REDUCE, emission, w, h, size=size, channels=1)
    if sigma >= 0.1:
        halo = blur(halo, sigma, size, False)
    return run(_GLOW, src, emission, halo, *size, active, c_float(p["intensity"]), *tint)
