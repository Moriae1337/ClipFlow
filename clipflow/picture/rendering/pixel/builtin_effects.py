"""Built-in effects in the same per-pixel language that agents use."""

from functools import lru_cache
from math import cos, hypot, radians, sin, tan
from typing import NamedTuple, Optional

import cv2
import numpy as np

from clipflow.core.contracts.effects.blur import (
    AberrationSample,
    BlurSample,
    DirectionalBlurSample,
    SharpenSample,
    ZoomBlurSample,
)
from clipflow.core.contracts.effects.lights import LightSample, RaySample
from clipflow.core.contracts.effects.pixel_code import PixelProgram, PixelSample, parse_effect
from clipflow.core.contracts.effects.stylization import StyleSample
from clipflow.core.contracts.effects.transform import MotionTileSample, TransformSample
from clipflow.core.contracts.effects.warps import MirrorSample, OpticsSample

_FREE = "control(0, -1e9, 1e9)"

_WARP = f"""
a = {_FREE}
b = {_FREE}
c = {_FREE}
d = {_FREE}
e = {_FREE}
f = {_FREE}
def warp(x, y, src):
    return src(a * x + b * y + c, d * x + e * y + f)
def effect(src):
    return warp(src)
"""
_MIRROR = f"""
nx = {_FREE}
ny = {_FREE}
px = {_FREE}
py = {_FREE}
amount = control(1, 0, 1)
def fold(x, y, src):
    a, b, c, d = src(x, y)
    away = (x - px) * nx + (y - py) * ny
    if away > 0.00001:
        p, q, r, s = src(x - 2 * away * nx, y - 2 * away * ny)
        a, b, c, d = mix(a, p, amount), mix(b, q, amount), mix(c, r, amount), mix(d, s, amount)
    return a, b, c, d
def effect(src):
    return fold(src)
"""
_SCANLINES = f"""
dx = {_FREE}
dy = {_FREE}
phase = {_FREE}
intensity = {_FREE}
def shade(x, y, src):
    r, g, b = src(x, y)
    t = (x + 0.5 - width / 2) * dx + (y + 0.5 - height / 2) * dy - phase
    k = 1 - intensity * (0.5 + 0.5 * cos(2 * pi * t))
    return r * k, g * k, b * k
def effect(src):
    return shade(src)
"""
_LINE = f"""
dx = {_FREE}
dy = {_FREE}
def line(x, y, src):
    s0 = 0
    s1 = 0
    s2 = 0
    s3 = 0
    for i in range(13):
        t = i / 12 - 0.5
        a, b, c, d = src(x - dx * t, y - dy * t)
        s0 += a
        s1 += b
        s2 += c
        s3 += d
    return s0 / 13, s1 / 13, s2 / 13, s3 / 13
def effect(src):
    return line(src)
"""
_ZOOM = f"""
amount = {_FREE}
cx = {_FREE}
cy = {_FREE}
def zoom(x, y, src):
    s0 = 0
    s1 = 0
    s2 = 0
    s3 = 0
    for i in range(13):
        k = 1 / (1 + amount * i / 12)
        a, b, c, d = src(cx + (x - cx) * k, cy + (y - cy) * k)
        s0 += a
        s1 += b
        s2 += c
        s3 += d
    return s0 / 13, s1 / 13, s2 / 13, s3 / 13
def effect(src):
    return zoom(src)
"""
_FADE = """
level = control(1, 0, 1)
def fade(x, y, src):
    a, b, c, d = src(x, y)
    return a * level, b * level, c * level, d * level
def effect(src):
    return fade(src)
"""
_BLUR = """
radius = control(0, 0, 0.25)
def same(x, y, src):
    return src(x, y)
def read(x, y, soft):
    return soft(x, y)
def effect(src):
    base = same(src)
    soft = blur(base, radius)
    return read(soft)
"""
_SHARPEN = """
radius = control(0.002, 0.0001, 0.05)
amount = control(0.5, 0, 4)
def same(x, y, src):
    return src(x, y)
def detail(x, y, src, soft):
    a, b, c, d = src(x, y)
    p, q, r, s = soft(x, y)
    k = d / s if s > 0 else 0
    return a + (a - p * k) * amount, b + (b - q * k) * amount, c + (c - r * k) * amount, d
def effect(src):
    base = same(src)
    soft = blur(base, radius)
    return detail(src, soft)
"""
_OPTICS = f"""
cx = {_FREE}
cy = {_FREE}
theta = {_FREE}
scale = {_FREE}
far = {_FREE}
reverse = {_FREE}
def bend(x, y, src):
    dx = x - cx
    dy = y - cy
    r = hypot(dx, dy) / far
    gain = 1
    if r > 0:
        if reverse > 0:
            gain = atan2(scale * r, 1) / theta / r
        else:
            gain = tan(theta * r) / scale / r
    return src(cx + dx * gain, cy + dy * gain)
def effect(src):
    return bend(src)
"""
_TINT = "red = control(1, 0, 1)\ngreen = control(1, 0, 1)\nblue = control(1, 0, 1)\n"
_GLOW = _TINT + """
intensity = control(0.35, 0, 1)
radius = control(0.015, 0.0001, 0.25)
hue = control(0, 0, 360)
hue_radius = control(7, 0, 180)
feather = control(8, 0.01, 180)
min_chroma = control(0.18, 0, 0.999)
def select(x, y, src):
    r, g, b = src(x, y)
    top = max(r, g, b)
    chroma = top - min(r, g, b)
    span = max(chroma, 0.000001)
    angle = (g - b) / span if top == r else (2 + (b - r) / span if top == g else 4 + (r - g) / span)
    away = abs(angle * 60 % 360 - hue % 360)
    away = min(away, 360 - away)
    near = clamp((hue_radius + feather - away) / feather, 0, 1)
    vivid = clamp((chroma - min_chroma) / min(0.08, 1 - min_chroma), 0, 1)
    weight = near * near * (3 - 2 * near) * vivid * vivid * (3 - 2 * vivid)
    return weight, weight, weight
def light(x, y, src, halo):
    r, g, b = src(x, y)
    h, unused1, unused2 = halo(x, y)
    return r + (1 - r) * h * red * intensity, g + (1 - g) * h * green * intensity, b + (1 - b) * h * blue * intensity
def effect(src):
    mask = select(src)
    halo = blur(mask, radius)
    return light(src, halo)
"""
_HIGHLIGHTS = _TINT + """
intensity = control(0.35, 0, 1)
radius = control(0.015, 0.0001, 0.25)
threshold = control(0.5, 0, 0.999)
softness = control(0.2, 0.001, 1)
fringe = control(0, 0, 1)
def select(x, y, src):
    r, g, b = src(x, y)
    t = clamp((luma(r, g, b) - threshold) / min(softness, 1 - threshold), 0, 1)
    weight = t * t * (3 - 2 * t)
    return r * weight * red, g * weight * green, b * weight * blue
def light(x, y, src, halo, core):
    r, g, b = src(x, y)
    hr, hg, hb = halo(x, y)
    if fringe > 0:
        cr, cg, cb = core(x, y)
        hr = max(hr - cr, 0)
        hg = max(hg - cg, 0)
        hb = max(hb - cb, 0)
    return r + (1 - r) * hr * intensity, g + (1 - g) * hg * intensity, b + (1 - b) * hb * intensity
def effect(src):
    core = select(src)
    halo = blur(core, radius)
    return light(src, halo, core)
"""
_FLASH = _TINT + """
def flash(x, y, src):
    return red, green, blue
def effect(src):
    return flash(src)
"""
_VIGNETTE = """
center_x = control(0.5, 0, 1)
center_y = control(0.5, 0, 1)
intensity = control(0.45, 0, 1)
radius = control(0.45, 0, 2)
feather = control(0.8, 0.001, 2)
def shade(x, y, src):
    r, g, b = src(x, y)
    far = 2 * hypot((x + 0.5) / width - center_x, (y + 0.5) / height - center_y)
    t = clamp((far - radius) / feather, 0, 1)
    k = 1 - intensity * t * t * (3 - 2 * t)
    return r * k, g * k, b * k
def effect(src):
    return shade(src)
"""
# Colors are clipped to RGB before they move, so interpolation sees the same values as in OpenCV.
_SPLIT = """
offset_x = control(0, -0.25, 0.25)
offset_y = control(0, -0.25, 0.25)
def convert(x, y, src):
    return src(x, y)
def split(x, y, src, base):
    r, unused1, unused2 = base(x - offset_x * width, y - offset_y * height)
    unused3, g, unused4 = base(x, y)
    unused5, unused6, b = base(x + offset_x * width, y + offset_y * height)
    return r, g, b
def effect(src):
    base = convert(src)
    return split(src, base)
"""
_ABERRATION = f"""
amount = control(0, -0.25, 0.25)
cx = {_FREE}
cy = {_FREE}
def convert(x, y, src):
    return src(x, y)
def spread(x, y, src, base):
    r, unused1, unused2 = base(x + (cx - x) * amount, y + (cy - y) * amount)
    unused3, g, unused4 = base(x, y)
    unused5, unused6, b = base(x - (cx - x) * amount, y - (cy - y) * amount)
    return r, g, b
def effect(src):
    base = convert(src)
    return spread(src, base)
"""
_CHROMATIC_BLUR = """
red = control(0, 0, 0.25)
green = control(0, 0, 0.25)
blue = control(0, 0, 0.25)
def convert(x, y, src):
    return src(x, y)
def join(x, y, src, first, second, third):
    r, unused1, unused2 = first(x, y)
    unused3, g, unused4 = second(x, y)
    unused5, unused6, b = third(x, y)
    return r, g, b
def effect(src):
    base = convert(src)
    first = blur(base, red)
    second = blur(base, green)
    third = blur(base, blue)
    return join(src, first, second, third)
"""
# The origin lies on the canvas, so every step toward it stays inside the picture.
_RAYS = _TINT + f"""
cx = {_FREE}
cy = {_FREE}
length = control(0.45, 0, 1)
threshold = control(0.65, 0, 0.999)
intensity = control(1, 0, 8)
decay = control(2, 0, 10)
def select(x, y, src):
    r, g, b = src(x, y)
    light = clamp((luma(r, g, b) - threshold) / (1 - threshold), 0, 1)
    return light, light, light
def cast(x, y, src, light):
    total = 0
    for i in range(48):
        t = (i + 0.5) / 48
        a, unused1, unused2 = light(x + (cx - x) * t * length, y + (cy - y) * t * length)
        total += a * exp(-decay * t)
    k = min(total * intensity / 48, 1)
    r, g, b = src(x, y)
    return r + (1 - r) * k * red, g + (1 - g) * k * green, b + (1 - b) * k * blue
def effect(src):
    light = select(src)
    return cast(src, light)
"""
_LIGHTS = {"glow": _GLOW, "bloom": _HIGHLIGHTS, "halation": _HIGHLIGHTS, "flash": _FLASH, "vignette": _VIGNETTE,
           "rgb_split": _SPLIT}


class Call(NamedTuple):
    """One effect at one instant, ready for either backend."""

    program: PixelProgram
    params: dict[str, float]
    mix: float = 1.0
    border: str = "reflect101"


@lru_cache(maxsize=None)
def _native(source: str) -> PixelProgram:
    return parse_effect(source, 4)


AVERAGE = _native("""
share = control(0.5, 0, 1)
def same(x, y, src):
    return src(x, y)
def join(x, y, total, new):
    a, b, c, d = total(x, y)
    p, q, r, s = new(x, y)
    return mix(a, p, share), mix(b, q, share), mix(c, r, share), mix(d, s, share)
def effect(src):
    other = same(src)
    return join(src, other)
""")


_EDGES = {"mirror": "reflect", "repeat": "wrap", "transparent": "zero"}


def _tint(value: str) -> dict[str, float]:
    return {name: int(value[i : i + 2], 16) / 255 for name, i in zip(("red", "green", "blue"), (1, 3, 5))}


def _warp(op: TransformSample, border: str) -> Call:
    angle = radians(op.rotation_deg)
    c, s = op.scale * cos(angle), op.scale * sin(angle)
    x, y = op.map_point(0.5, 0.5)
    inverse = cv2.invertAffineTransform(np.array([[c, -s, x - 0.5], [s, c, y - 0.5]]))
    return Call(_native(_WARP), dict(zip("abcdef", map(float, inverse.ravel()))), border=border)


def _soften(op: BlurSample, side: int) -> Optional[Call]:
    # Stretched and extremely wide blurs are rare, so they keep the OpenCV version.
    if op.sigma_px != op.perpendicular_px or op.sigma_px > side / 4:
        return None
    return Call(_native(_BLUR), {"radius": op.sigma_px / side})


def _bend(op: OpticsSample, width: int, height: int) -> Optional[Call]:
    far = hypot(max(op.x_px, width - 1 - op.x_px), max(op.y_px, height - 1 - op.y_px))
    theta = radians(op.fov_deg) / 2
    if not far or theta < 1e-4:
        return None
    params = dict(cx=op.x_px, cy=op.y_px, theta=theta, scale=theta + op.compensation * (tan(theta) - theta), far=far,
                  reverse=float(op.mode == "reverse"))
    return Call(_native(_OPTICS), params, border=_EDGES[op.edge])


def translate_sample(op, width: int, height: int) -> Optional[Call]:
    """Describe a sampled effect in the per-pixel language, or return `None` to keep its OpenCV version."""
    if isinstance(op, PixelSample):
        return Call(parse_effect(op.code), op.params, op.mix)
    if isinstance(op, float):
        return Call(_native(_FADE), {"level": op})
    if isinstance(op, TransformSample):
        return _warp(op, "reflect101")
    if isinstance(op, MotionTileSample):
        return _warp(op.transform, _EDGES[op.mode])
    if isinstance(op, MirrorSample):
        angle = radians(op.angle_deg % 360)
        params = dict(nx=round(cos(angle), 15), ny=round(sin(angle), 15), px=op.x_px, py=op.y_px, amount=op.amount)
        return Call(_native(_MIRROR), params, border=_EDGES[op.edge])
    if isinstance(op, DirectionalBlurSample):
        reach, angle = op.length * min(width, height), radians(op.angle_deg)
        return Call(_native(_LINE), dict(dx=cos(angle) * reach, dy=sin(angle) * reach))
    if isinstance(op, ZoomBlurSample):
        return Call(_native(_ZOOM), dict(amount=op.amount, cx=op.center_x * width - 0.5, cy=op.center_y * height - 0.5))
    if isinstance(op, BlurSample):
        return _soften(op, min(width, height))
    if isinstance(op, SharpenSample) and op.radius * min(width, height) >= 0.1:  # OpenCV skips narrower ones.
        return Call(_native(_SHARPEN), dict(radius=op.radius, amount=op.amount))
    if isinstance(op, OpticsSample):
        return _bend(op, width, height)
    if isinstance(op, AberrationSample):
        return Call(parse_effect(_ABERRATION), dict(amount=op.amount, cx=op.x_px, cy=op.y_px))
    if isinstance(op, StyleSample) and op.kind == "scanlines" and op.params["intensity"]:
        p = op.params
        angle = radians(p["angle_deg"] % 360)
        return Call(parse_effect(_SCANLINES), dict(dx=-sin(angle) / p["period"], dy=cos(angle) / p["period"],
                                                  phase=p["phase"] % 1, intensity=p["intensity"]))
    if isinstance(op, StyleSample) and op.kind == "chromatic_blur" and max(op.params.values()) <= 0.25:
        return Call(parse_effect(_CHROMATIC_BLUR), dict(op.params))
    if isinstance(op, RaySample):
        params = {name: getattr(op, name) for name in ("length", "threshold", "intensity", "decay")}
        return Call(parse_effect(_RAYS), dict(params, cx=op.x_px, cy=op.y_px, **_tint(op.tint)))
    if isinstance(op, LightSample):
        params = dict(op.params)
        if op.kind in ("glow", "bloom", "halation", "flash"):
            params |= _tint(op.tint or ("#FF541F" if op.kind == "halation" else "#FFFFFF"))
        if op.kind == "halation":
            params["fringe"] = 1.0
        return Call(parse_effect(_LIGHTS[op.kind]), params, op.mix)
    return None


def is_identity(op) -> bool:
    """Skip passes that cannot change the picture."""
    if isinstance(op, float):
        return op == 1
    if isinstance(op, DirectionalBlurSample):
        return not op.length
    if isinstance(op, ZoomBlurSample):
        return not op.amount
    if isinstance(op, BlurSample):
        return not op.sigma_px
    if isinstance(op, (AberrationSample, MirrorSample, SharpenSample)):
        return not op.amount
    if isinstance(op, RaySample):
        return not op.intensity or not op.length
    if isinstance(op, PixelSample):
        return not op.mix
    if isinstance(op, LightSample):
        return not op.mix or not op.params.get("intensity", 1) or (
            op.kind == "rgb_split" and not (op.params["offset_x"] or op.params["offset_y"]))
    return False
