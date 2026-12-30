"""Check, time and explain effects that an agent writes as per-pixel code."""

import time
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.effects.pixel_code import FUNCTIONS, MAX_LOOP, VALUES, PixelEffect, parse_effect
from clipflow.picture.rendering.pixel.engine import backend, render_picture

HEAT_HAZE = '''"""Warm air bends the picture in slow waves."""
strength = control(0.006, 0, 0.05)
speed = control(6, 0, 40)
def bend(x, y, src):
    wave = noise(x / width * 9, y / height * 14 + time * speed) - 0.5
    drift = noise(x / width * 21 + 40, y / height * 30 + time * speed * 1.7) - 0.5
    push = (wave + drift * 0.5) * strength * height
    r, g, b = src(x + push, y + push * 0.4)
    return r, g, b
def effect(src):
    return bend(src)
'''
RED_LIGHT = '''"""Strong reds shine onto everything around them."""
strength = control(0.9, 0, 2)
radius = control(0.04, 0.001, 0.25)
def pick(x, y, src):
    r, g, b = src(x, y)
    red = smooth(0.15, 0.5, r - max(g, b))
    return r * red, g * red, b * red
def add(x, y, src, halo):
    r, g, b = src(x, y)
    hr, hg, hb = halo(x, y)
    return screen(r, min(hr * strength, 1)), screen(g, min(hg * strength, 1)), screen(b, min(hb * strength, 1))
def effect(src):
    reds = pick(src)
    halo = blur(reds, radius)
    return add(src, halo)
'''
IMPACT = '''"""Ink-like contrast with radial streaks for one hit."""
amount = control(1, 0, 1)
center_x = control(0.5, 0, 1)
center_y = control(0.5, 0, 1)
def streak(x, y, src):
    dx = x - center_x * width
    dy = y - center_y * height
    light = 0
    for i in range(12):
        k = 1 - i / 12 * 0.12 * amount
        r, g, b = src(center_x * width + dx * k, center_y * height + dy * k)
        light += luma(r, g, b) / 12
    ray = noise(atan2(dy, dx) * 26, frame * 7)
    edge = smooth(0.25, 0.9, hypot(dx, dy) / height)
    ink = smooth(0.38, 0.46, light + (ray - 0.5) * edge * amount)
    return ink, ink, ink
def effect(src):
    return streak(src)
'''


class PixelCheck(BaseModel):
    """Code to check at the output size. Empty options return the guide."""

    model_config = ConfigDict(extra="forbid")
    code: Optional[str] = None
    params: dict = Field(default_factory=dict)
    width: int = Field(default=1920, ge=16, le=4096, multiple_of=2)
    height: int = Field(default=1080, ge=16, le=4096, multiple_of=2)


def guide() -> dict:
    """Describe the language with working examples."""
    return dict(
        use="Write a look the catalog lacks. It runs on any graphics card and falls back to the processor.",
        rules=[
            "control(default, lowest, highest) declares a parameter. params sets or animates it with ScalarCurve.",
            "A pass is def name(x, y, src): it reads r, g, b = src(x, y) and returns three values from 0 to 1.",
            "x and y are pixels. Multiply sizes by width or height so the look survives another resolution.",
            "effect(src) calls passes in order. blur(picture, radius) takes a share of the shorter side.",
            "The returned pass takes src first. Alpha is kept, and mix blends the result with the original.",
            f"for i in range(N) allows N up to {MAX_LOOP}. A def without pictures is a plain helper returning one number.",
            "time runs from 0 to 1 over the effect. frame is its frame number. Use them for motion.",
        ],
        functions=sorted([*FUNCTIONS, "blur"]), values=list(VALUES),
        steps=["Check code with clipflow.sdk.check_pixel_code.", "Compare it via clipflow.sdk.audition, passing stack as one candidate.",
               "Animate params to fit the hit, then apply the stack via a clip's effect_stack."],
        examples=dict(heat_haze=HEAT_HAZE, red_light=RED_LIGHT, impact=IMPACT),
        stack={"effects": [{"kind": "pixel_code", "code": "...", "params": {
            "strength": {"keys": [{"at": 0, "value": 0}, {"at": 0.3, "value": 0.9}, {"at": 1, "value": 0}]}}, "mix": 1}]},
    )


def check_pixel_code(options: dict) -> dict:
    """Validate code, then time it on a synthetic picture at the output size.

    Raises:
        ValueError: With the first line that needs a change.
    """
    request = PixelCheck.model_validate(options)
    if request.code is None:
        return guide()
    program = parse_effect(request.code)
    effect = PixelEffect(code=request.code, params=request.params)
    stack = EffectStack(effects=(effect,))
    width, height = request.width, request.height
    raw = np.empty((height * 3 // 2, width), np.uint8)
    raw[:] = np.linspace(16, 235, width)
    seconds = []
    for frame in range(5):
        started = time.perf_counter()
        wait = render_picture(raw, width, height, stack, frame, 5, fallback=lambda image, op: image)
        if wait is None:
            raise ValueError("Code effects are off. Unset CLIPFLOW_EFFECTS and check that Numba is installed.")
        wait()
        seconds.append(time.perf_counter() - started)  # The first frame also compiles the code.
    return dict(
        valid=True, engine=getattr(backend(), "name", "processor"), passes=[s.function for s in program.steps],
        controls={name: dict(default=c.default, lowest=c.low, highest=c.high) for name, c in program.controls.items()},
        compile_ms=round(1000 * (seconds[0] - min(seconds[1:]))), ms_per_frame=round(1000 * min(seconds[1:]), 1),
        next="Compare it on the shot via clipflow.sdk.audition, then check faces and edges at full size.",
    )
