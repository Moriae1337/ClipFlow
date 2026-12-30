"""Built-in effects in the same per-pixel language that agents use."""

from functools import lru_cache
from math import cos, radians, sin
from typing import NamedTuple, Optional

import cv2

from clipflow.core.contracts.effects.blur import (
    AberrationSample,
    BlurSample,
    DirectionalBlurSample,
    ZoomBlurSample,
)
from clipflow.core.contracts.effects.lights import LightSample
from clipflow.core.contracts.effects.pixel_code import PixelProgram, PixelSample, parse_effect
from clipflow.core.contracts.effects.transform import MotionTileSample, TransformSample
from clipflow.picture.rendering.raster.draw_warps import transform_matrix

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
_BLUR_SAMPLES = """def {name}(x, y, src):
    s0 = 0
    s1 = 0
    s2 = 0
    s3 = 0
    for i in range(13):
        {step}
        a, b, c, d = src({coordinates})
        s0 += a
        s1 += b
        s2 += c
        s3 += d
    return s0 / 13, s1 / 13, s2 / 13, s3 / 13
def effect(src):
    return {name}(src)
"""
_LINE = f"""
dx = {_FREE}
dy = {_FREE}
""" + _BLUR_SAMPLES.format(name="line", step="t = i / 12 - 0.5", coordinates="x - dx * t, y - dy * t")
_ZOOM = f"""
amount = {_FREE}
cx = {_FREE}
cy = {_FREE}
""" + _BLUR_SAMPLES.format(
    name="zoom", step="k = 1 / (1 + amount * i / 12)", coordinates="cx + (x - cx) * k, cy + (y - cy) * k"
)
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
_TINT = "red = control(1, 0, 1)\ngreen = control(1, 0, 1)\nblue = control(1, 0, 1)\n"
_FLASH = _TINT + """
def flash(x, y, src):
    return red, green, blue
def effect(src):
    return flash(src)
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
    inverse = cv2.invertAffineTransform(transform_matrix(op))
    return Call(_native(_WARP), dict(zip("abcdef", map(float, inverse.ravel()))), border=border)


def _soften(op: BlurSample, side: int) -> Optional[Call]:
    # Stretched and extremely wide blurs are rare, so they keep the OpenCV version.
    if op.sigma_px != op.perpendicular_px or op.sigma_px > side / 4:
        return None
    return Call(_native(_BLUR), {"radius": op.sigma_px / side})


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
    if isinstance(op, DirectionalBlurSample):
        reach, angle = op.length * min(width, height), radians(op.angle_deg)
        return Call(_native(_LINE), dict(dx=cos(angle) * reach, dy=sin(angle) * reach))
    if isinstance(op, ZoomBlurSample):
        return Call(_native(_ZOOM), dict(amount=op.amount, cx=op.center_x * width - 0.5, cy=op.center_y * height - 0.5))
    if isinstance(op, BlurSample):
        return _soften(op, min(width, height))
    if isinstance(op, AberrationSample):
        return Call(parse_effect(_ABERRATION), dict(amount=op.amount, cx=op.x_px, cy=op.y_px))
    if isinstance(op, LightSample):
        return Call(parse_effect(_FLASH), _tint(op.tint or "#FFFFFF"), op.mix)
    return None


def is_identity(op) -> bool:
    """Skip passes that cannot change the picture."""
    if isinstance(op, float):
        return op == 1
    if isinstance(op, DirectionalBlurSample):
        return not op.length
    if isinstance(op, BlurSample):
        return not op.sigma_px
    if isinstance(op, (AberrationSample, ZoomBlurSample)):
        return not op.amount
    if isinstance(op, (PixelSample, LightSample)):
        return not op.mix
    return False
