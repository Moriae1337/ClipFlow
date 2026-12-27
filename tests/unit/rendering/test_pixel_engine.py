"""Compare the fast effect engine with the OpenCV renderer and between its two backends."""

import numpy as np
import pytest

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.effects.pixel_code import PixelCodeError, PixelEffect, parse_effect
from clipflow.picture.effects.pixel_lab import check_pixel_code, guide
from clipflow.picture.rendering.effect_preview import _layer, _pack
from clipflow.picture.rendering.pixel import engine
from clipflow.picture.rendering.pixel.opencl import OpenCLError, devices
from clipflow.picture.rendering.raster.stack_cpu import apply_sample, render_stack

WIDTH, HEIGHT, FRAMES = 192, 108, 9
MODES = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not devices(), reason="No OpenCL graphics card"))]
STACKS = {
    "linear_graph": [dict(kind="effect_graph", nodes=[
        dict(kind="apply", id="box", effect=dict(kind="box_blur")),
        dict(kind="apply", id="dim", source="box", effect=dict(kind="opacity", value=0.5)),
    ])],
    "spin": [dict(kind="spin_blur", angle_deg=33, center_x=0.17)],
    "spin_short": [dict(kind="spin_blur", angle_deg=1)],
    "spin_alpha": [dict(kind="opacity", value=0.55), dict(kind="spin_blur", angle_deg=145)],
    "box": [dict(kind="box_blur", radius_x=0.015, radius_y=0.035, passes=2)],
    "lens": [dict(kind="camera_lens_blur", blades=5, radius=0.04, rotation_deg=45)],
    "compound": [dict(kind="compound_blur", max_sigma=0.035, blur_map="inverted_luma")],
    "mask": [dict(kind="mask", shape="ellipse", feather=0.03)],
    "scanlines": [dict(kind="scanlines", angle_deg=37, period=5)],
    "transform": [dict(kind="transform", scale=1.1, rotation_deg=3, offset_x=0.02)],
    "small": [dict(kind="transform", scale=0.6), dict(kind="opacity", value=0.5)],
    "tile": [dict(kind="motion_tile", mode="repeat", transform=dict(scale=0.5))],
    "shake": [dict(kind="camera_shake", amplitude=0.03)],
    "line": [dict(kind="directional_blur", length=0.05, angle_deg=33)],
    "zoom": [dict(kind="zoom_blur", amount=0.1)],
    "glow": [dict(kind="glow", params=dict(radius=0.06, intensity=0.9))],
    "bloom": [dict(kind="bloom")],
    "halation": [dict(kind="halation", tint="#FF8040")],
    "vignette": [dict(kind="vignette")],
    "flash": [dict(kind="flash", mix=0.4, tint="#FF8040")],
    "split": [dict(kind="rgb_split")],
    "blur": [dict(kind="blur", sigma=0.03)],
    "wide_blur": [dict(kind="blur", sigma=0.15)],
    "rays": [dict(kind="light_rays", threshold=0.3, tint="#FFC080", center_x=0.3)],
    "aberration": [dict(kind="chromatic_aberration", amount=0.04, center_y=0.2)],
    "color_blur": [dict(kind="chromatic_blur", red=0.03, blue=0.08)],
    "fisheye": [dict(kind="optics_compensation", fov_deg=100.0, center_x=0.4)],
    "unfold": [dict(kind="optics_compensation", mode="reverse", edge="transparent")],
    "sharpen": [dict(kind="sharpen", amount=0.8)],
    "faded_sharpen": [dict(kind="transform", scale=0.6), dict(kind="sharpen", radius=0.004)],
    "mirror": [dict(kind="mirror", center_x=0.4)],
    "tilted_mirror": [dict(kind="mirror", angle_deg=30, amount=0.6, edge="repeat")],
    "unsupported_between": [dict(kind="transform", scale=1.05), dict(kind="ripple"), dict(kind="bloom")],
}

# Wide blurs run on a reduced picture, and OpenCV rounds warp positions to 1/32 pixel.
TOLERANCE = {"wide_blur": 5, "aberration": 2}


@pytest.fixture
def raw():
    picture = np.random.default_rng(4).integers(16, 235, (HEIGHT * 3 // 2 // 6, WIDTH // 6), np.uint8)
    return np.ascontiguousarray(picture.repeat(6, 0).repeat(6, 1))


def _fast(raw, stack, frame=3, **options):
    def fallback(image, op):
        return apply_sample(image, op, frame=frame, scope=1, yuv=True)

    return engine.render_picture(raw, WIDTH, HEIGHT, stack, frame, FRAMES, fallback=fallback, **options)()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", STACKS)
def test_fast_effects_stay_within_one_level(name, mode, raw, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", mode)
    stack = EffectStack(effects=STACKS[name])
    expected = _pack(render_stack(_layer(raw, WIDTH, HEIGHT), stack, 3, frame_count=FRAMES, yuv=True))
    difference = np.abs(_fast(raw, stack).astype(int) - expected)
    assert difference.max() <= TOLERANCE.get(name, 1)
    assert difference.mean() < 0.5


@pytest.mark.parametrize("mode", MODES)
def test_motion_blur_averages_the_same_shutter_poses(mode, raw, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", mode)
    move = {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 0.4}]}
    stack = EffectStack(effects=[dict(kind="transform", offset_x=move)], motion_blur=dict(samples=4, shutter_degrees=180))
    layer = _layer(raw, WIDTH, HEIGHT)
    expected = render_stack(layer, stack, 3, frame_count=FRAMES, segment_start=2, segment_end=7, yuv=True)
    np.testing.assert_allclose(_fast(layer, stack, as_layer=True, segment=(2, 7)), expected, atol=0.6)


@pytest.mark.parametrize("code", guide()["examples"].values(), ids=guide()["examples"])
@pytest.mark.skipif(not devices(), reason="No OpenCL graphics card")
def test_agent_code_looks_the_same_with_and_without_a_graphics_card(code, raw, monkeypatch):
    stack = EffectStack(effects=[PixelEffect(code=code)])
    results = []
    for mode in ("cpu", "gpu"):
        monkeypatch.setenv("CLIPFLOW_EFFECTS", mode)
        results.append(_fast(raw, stack).astype(int))
    difference = np.abs(results[0] - results[1])
    # Hard thresholds may land on either side in a few pixels.
    assert (difference <= 1).mean() > 0.995
    assert np.abs(results[0] - raw).mean() > 0.2


def test_language_operators_match_python(raw, monkeypatch):
    code = """
def shape(v):
    return v ** 2 % 0.3
def paint(x, y, src):
    r, g, b = src(x, y)
    total = 0
    for i in range(4):
        if i > 1 and not x < 0:
            total += i / 10
    return total, shape(0.8), round(0.6) if y >= 0 else r
def effect(src):
    return paint(src)
"""
    layer = np.ones((HEIGHT, WIDTH, 4), np.float32)
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "cpu")
    result = render_stack(layer, EffectStack(effects=[PixelEffect(code=code)]), 0, frame_count=2)
    np.testing.assert_allclose(result[5, 5], (0.5, 0.8**2 % 0.3, 1, 1), atol=1e-5)


@pytest.mark.parametrize("code,message", [
    ("import os", "Line 1"),
    ("def p(x, y, src):\n    r, g, b = src(x, y)\n    return open(r), g, b\ndef effect(src):\n    return p(src)", "Line 3: open"),
    ("def p(x, y, src):\n    while 1:\n        r = 1\n    return r, r, r\ndef effect(src):\n    return p(src)", "Line 2"),
    ("def p(x, y, src):\n    return src.a, 0, 0\ndef effect(src):\n    return p(src)", "Line 2"),
    ("def p(x, y, src):\n    r, g, b = src(x, y)\n    for i in range(999):\n        r += 1\n    return r, g, b\n"
     "def effect(src):\n    return p(src)", "Line 3"),
])
def test_unsafe_or_unknown_code_names_its_line(code, message):
    with pytest.raises(PixelCodeError, match=message):
        parse_effect(code)


def test_controls_reject_unknown_names_and_overshoot():
    code = guide()["examples"]["red_light"]
    with pytest.raises(ValueError, match="Unknown controls"):
        PixelEffect(code=code, params={"size": 1})
    with pytest.raises(ValueError, match="radius"):
        PixelEffect(code=code, params={"radius": {"keys": [{"at": 0, "value": 0.1}, {"at": 1, "value": 0.9}]}})
    assert check_pixel_code(dict(code=code, width=64, height=64))["controls"]["radius"]["highest"] == 0.25


@pytest.mark.skipif(not devices(), reason="No OpenCL graphics card")
def test_driver_failure_continues_on_the_processor(raw, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "gpu")
    monkeypatch.setattr(engine, "_failed", set())
    card = engine.backend()

    def fail(*_):
        raise OpenCLError("Out of memory.")

    monkeypatch.setattr(card, "run", fail)
    stack = EffectStack(effects=STACKS["transform"])
    result = _fast(raw, stack)
    assert engine.backend().name == "processor"
    expected = _pack(render_stack(_layer(raw, WIDTH, HEIGHT), stack, 3, frame_count=FRAMES, yuv=True))
    assert np.abs(result.astype(int) - expected).max() <= 1
