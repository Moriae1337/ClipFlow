"""Apply spatial fields and resample premultiplied layers on the graphics card."""

from collections import OrderedDict
from ctypes import c_float

import cv2
import numpy as np

from clipflow.core.contracts.effects.generators import GeneratorSample, NoiseSample
from clipflow.core.contracts.effects.lights import FlareSample, SweepSample
from clipflow.core.contracts.effects.warps import CornerPinSample, PolarSample
from clipflow.core.contracts.mask import MaskSample
from clipflow.picture.rendering.pixel.contours import COLOR
from clipflow.picture.rendering.pixel.translate import OPENCL
from clipflow.picture.rendering.raster import draw_generators, draw_lights, draw_warps
from clipflow.picture.rendering.raster.blend import hex_color
from clipflow.picture.rendering.raster.stack_cpu import mask_coverage

_FILL = """
__kernel void run(__global float4* out, int W, int H, __global const float4* p,
                  __global const float* field, int mode) {
    int i = get_global_id(1)*W + get_global_id(0);
    if (mode == 0) out[i] = p[i] * field[i];
    else if (mode == 1) out[i] = (float4)(16.0f + 219.0f*field[i], 128, 128, 1) * p[i].w;
    else out[i] = (float4)(vload3(i, field), 1) * p[i].w;
}
"""

_SWEEP = COLOR + """
__kernel void run(__global float4* out, int W, int H, __global const float4* p,
                  __global const float* gain, float intensity, float r, float g, float b) {
    int i = get_global_id(1)*W + get_global_id(0);
    if (gain[i] < 0 || p[i].w <= 0) { out[i] = p[i]; return; }
    float3 c = decode(p[i]);
    out[i] = encode(c + (1.0f-c)*(gain[i]*intensity)*(float3)(r,g,b), p[i].w);
}
"""

_FLARE = COLOR + """
static float profile(float distance) {
    float t = fmax(1.0f - fabs(distance), 0.0f);
    return t*t*(3.0f - 2.0f*t);
}
__kernel void run(__global float4* out, int W, int H, __global const float4* p,
                  float intensity, float red, float green, float blue, float cx, float cy,
                  float radius, float core, float halo, float ghost, float gx, float gy,
                  float streak, float length_px) {
    int x = get_global_id(0), y = get_global_id(1), i = y*W + x;
    float dx = x-cx, dy = y-cy, r = hypot(dx,dy)/radius;
    float gain = core*(profile(r*6) + 0.5f*profile(r)) + halo*profile((r-1)*7);
    if (ghost) {
        float d = hypot(x-gx, y-gy)/radius;
        gain += ghost*(0.5f*profile(d*1.6f) + profile((d-0.47f)*14));
    }
    if (streak && length_px)
        gain += streak*profile(dx/fmax(length_px, 1e-6f))*profile(dy/fmax(0.5f, radius*0.065f));
    if (gain <= 0 || p[i].w <= 0) { out[i] = p[i]; return; }
    float3 light = -expm1(-gain*intensity*(float3)(red,green,blue));
    float3 c = decode(p[i]);
    out[i] = encode(c + (1.0f-c)*light, p[i].w);
}
"""

_REMAP = OPENCL + """
static int border(int i, int n, int mode) {
    if (mode == 0) return edge_zero(i,n);
    if (mode == 1) return edge_reflect(i,n);
    if (mode == 2) return edge_wrap(i,n);
    return clamp(i, 0, n-1);
}
static float4 tap(__global const float4* p, int W, int x, int y) {
    return x < 0 || y < 0 ? (float4)(0) : p[y*W+x];
}
__kernel void run(__global float4* out, int W, int H, __global const float4* p,
                  __global const float* field, int edge, int wrap) {
    int i = get_global_id(1)*W + get_global_id(0);
    float3 uv = edge == 3 ? vload3(i,field) : (float3)(vload2(i,field), 1);
    int2 base = convert_int2_sat_rtn(uv.xy);
    float2 t = uv.xy - floor(uv.xy);
    int x = base.x - wrap, mode = wrap ? 2 : edge;
    int l = border(x,W,mode), r = border(x+1,W,mode);
    int a = border(base.y,H,edge), b = border(base.y+1,H,edge);
    float4 top = mix(tap(p,W,l,a), tap(p,W,r,a), t.x);
    float4 bot = mix(tap(p,W,l,b), tap(p,W,r,b), t.x);
    out[i] = mix(top, bot, t.y) * uv.z;
}
"""


class Fields:
    """Keep up to 64 MiB of source-independent maps per device under its queue lock."""

    def __init__(self):
        self._maps = OrderedDict()

    def get(self, card, key, build):
        """Upload a new field once and retain its host storage until readback."""
        if key in self._maps:
            self._maps.move_to_end(key)
            return self._maps[key]
        array = np.ascontiguousarray(build(), dtype=np.float32)
        card._sent.append(array)
        buf = card.queue.write(array)
        limit = 64 << 20
        if buf.size <= limit:
            self._maps[key] = buf
            while len(self._maps) > 128 or sum(m.size for m in self._maps.values()) > limit:
                self._maps.popitem(last=False)
        return buf


def supported(op) -> bool:
    """Select fills, lights and geometry with device implementations."""
    return isinstance(op, (MaskSample, SweepSample, FlareSample, CornerPinSample, PolarSample)) or fills_frame(op)


def fills_frame(op) -> bool:
    """Return whether only the source alpha affects the output."""
    if isinstance(op, GeneratorSample):
        return op.kind in ("checkerboard", "gradient_ramp")
    return isinstance(op, NoiseSample) and op.turbulent


def _sweep(op, w, h):
    distance = draw_lights.sweep_distance(op, w, h)
    inside = distance < op.width_px / 2
    gain = np.full((h, w), -1, np.float32)
    gain[inside] = draw_lights.sweep_gain(op, distance[inside]) if op.softness else 1
    return gain


def _polar(op, w, h):
    maps = cv2.merge(draw_warps.polar_coordinates_maps(h, w, op))
    # Some OpenCV builds interpolate full coordinates, others quantize to 1/32 px.
    ramp = np.zeros((16, 16, 4), np.float32)
    ramp[:, 1] = 1
    x = np.full((16, 16), 0.01, np.float32)
    if cv2.remap(ramp, x, np.zeros_like(x), cv2.INTER_LINEAR)[0, 0, 0] == 0:
        maps *= 32
        np.rint(maps, out=maps)
        maps *= 1 / 32
    return maps


def _pin(op, w, h, matrix):
    # Match the four-channel OpenCV path because two-channel warps can round differently.
    grid = np.zeros((h, w, 4), np.float32)
    grid[..., 0] = np.arange(w)
    grid[..., 1] = np.arange(h)[:, None]
    xy = cv2.warpPerspective(grid, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.merge((xy[..., :2], draw_warps.corner_coverage(op, w, h)))


def render(card, picture, op):
    """Apply the sampled parameters to the current frame, including its alpha."""
    w, h = picture.width, picture.height

    def field(build, key=op):
        return card.fields.get(card, (w, h, key), build)

    def run(source, *args):
        out = card.queue.buffer(w * h * 16)
        kernel = card._kernel(source, lambda: source)
        card.queue.run(kernel, [out, w, h, picture.data, *args], (w, h))
        return out

    if isinstance(op, MaskSample):
        return run(_FILL, field(lambda: mask_coverage(op, w, h)), 0)
    if isinstance(op, NoiseSample):
        return run(_FILL, field(lambda: draw_generators.noise_field(op, w, h)), 1)
    if isinstance(op, GeneratorSample):
        key = op.kind, tuple(op.params.items()), op.colors, op.radial
        return run(_FILL, field(lambda: draw_generators.pattern(w, h, *key, "bt601"), key), 2)
    if isinstance(op, CornerPinSample):
        matrix = draw_warps.corner_matrix(op, w, h)
        if matrix is None:
            return picture.data
        return run(_REMAP, field(lambda: _pin(op, w, h, matrix)), 3, 0)
    if isinstance(op, PolarSample):
        if not op.amount:
            return picture.data
        edge = {"transparent": 0, "mirror": 1, "repeat": 2}[op.edge]
        maps = field(lambda: _polar(op, w, h))
        return run(_REMAP, maps, edge, int(op.mode == "wrap"))

    if not op.intensity or op.tint == "#000000":
        return picture.data
    light = op.intensity, *hex_color(op.tint)
    if isinstance(op, SweepSample):
        if not op.width_px:
            return picture.data
        return run(_SWEEP, field(lambda: _sweep(op, w, h)), *map(c_float, light))
    if not op.radius_px:
        return picture.data
    cx, cy = (w - 1) / 2, (h - 1) / 2
    gx = cx + (cx - op.x_px) * op.ghost_distance
    gy = cy + (cy - op.y_px) * op.ghost_distance
    args = (*light, op.x_px, op.y_px, max(op.radius_px, 1e-6), op.core, op.halo, op.ghost, gx, gy,
            op.streak, op.length_px)
    return run(_FLARE, *map(c_float, args))
