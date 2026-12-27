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
    "cartoon": [dict(kind="cartoon", smooth=0.02, levels=8, tint="#503222")],
    "cartoon_small": [dict(kind="cartoon")],
    "edge_glow": [dict(kind="edge_glow", radius=0.08, tint="#88EE00")],
    "edge_broad": [dict(kind="edge_glow", radius=0.19, intensity=3.4)],
    "edge_sharp": [dict(kind="edge_glow", radius=0, smooth=0)],
    "contours": [dict(kind="opacity", value=0.6), dict(kind="cartoon"), dict(kind="edge_glow")],
    "mask": [dict(kind="mask", shape="ellipse", feather=0.03)],
    "emboss": [dict(kind="emboss", color_mix=0.4, angle_deg=20, smooth=0.01)],
    "find_edges": [dict(kind="find_edges", invert=True, smooth=0)],
    "pixel_sort": [dict(kind="pixel_sort", threshold=0, mix=0.6)],
    "vertical_sort": [dict(kind="pixel_sort", threshold=0.4, axis="y", invert=True)],
    "checkerboard": [dict(kind="checkerboard")],
    "gradient": [dict(kind="gradient_ramp", shape="radial")],
    "turbulence": [dict(kind="turbulent_noise", seed=72, evolution=0.3)],
    "pin": [dict(kind="corner_pin", top_left=dict(x=0.12, y=0.03))],
    "polar": [dict(kind="polar_coordinates", rotation_deg=14)],
    "unwrap": [dict(kind="polar_coordinates", mode="unwrap", radius=1.2, edge="repeat")],
    "polar_mirror": [dict(kind="polar_coordinates", radius=0.2, edge="mirror")],
    "sweep": [dict(kind="light_sweep", tint="#809030", angle_deg=-15)],
    "hard_sweep": [dict(kind="light_sweep", softness=0, angle_deg=90)],
    "flare": [dict(kind="lens_flare", tint="#E08146")],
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
def test_fast_effects_stay_within_one_level(mode, raw, monkeypatch, subtests):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", mode)
    for name in STACKS:
        with subtests.test(name=name):
            stack = EffectStack(effects=STACKS[name])
            expected = _pack(render_stack(_layer(raw, WIDTH, HEIGHT), stack, 3, frame_count=FRAMES, yuv=True))
            difference = np.abs(_fast(raw, stack).astype(int) - expected)
            assert difference.max() <= TOLERANCE.get(name, 1)
            assert difference.mean() < 0.5


@pytest.mark.skipif(not devices(), reason="No OpenCL graphics card")
def test_device_filters_match_partial_coverage(raw, monkeypatch, subtests):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "gpu")
    layer = _layer(raw, WIDTH, HEIGHT)
    layer *= np.linspace(0, 1, WIDTH, dtype=np.float32)[None, :, None]
    layer[:, :20] = layer[:, 90:92] = layer[50:52] = 0
    for name in (
        "cartoon_small", "edge_glow", "emboss", "find_edges", "pixel_sort", "vertical_sort",
        "mask", "checkerboard", "gradient", "turbulence", "pin", "polar", "unwrap", "polar_mirror",
        "sweep", "hard_sweep", "flare",
    ):
        with subtests.test(name=name):
            stack = EffectStack(effects=STACKS[name])
            expected = render_stack(layer.copy(), stack, 3, frame_count=FRAMES, yuv=True)
            wait = engine.render_picture(layer.copy(), WIDTH, HEIGHT, stack, 3, FRAMES, as_layer=True,
                                         fallback=lambda *_: pytest.fail("Unexpected CPU fallback"))
            result = wait()
            np.testing.assert_allclose(result[..., 3], expected[..., 3], atol=1e-6)
            np.testing.assert_allclose(result, expected, atol=0.002)


@pytest.mark.skipif(not devices(), reason="No OpenCL graphics card")
def test_device_fields_follow_parameters_and_source(raw, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "gpu")
    for position, frame in [(0.25, raw), (0.75, raw), (0.25, 255 - raw)]:
        stack = EffectStack(effects=[dict(kind="light_sweep", position=position, width=0.3)])
        expected = render_stack(_layer(frame, WIDTH, HEIGHT), stack, 3, frame_count=FRAMES, yuv=True)
        np.testing.assert_allclose(_fast(frame, stack, as_layer=True), expected, atol=0.002)


@pytest.mark.skipif(not devices(), reason="No OpenCL graphics card")
def test_packed_fill_cache_owns_its_pixels(raw, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "gpu")
    for shape in ("linear", "radial", "linear"):
        stack = EffectStack(effects=[dict(kind="gradient_ramp", shape=shape)])
        expected = _pack(render_stack(_layer(raw, WIDTH, HEIGHT), stack, 3, frame_count=FRAMES, yuv=True))
        first = _fast(raw, stack)
        first.fill(0)
        np.testing.assert_allclose(_fast(255 - raw, stack), expected, atol=1)


@pytest.mark.skipif(not devices(), reason="No OpenCL graphics card")
def test_sort_line_limit_uses_the_selected_axis(monkeypatch):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "gpu")
    for axis, supported in (("x", False), ("y", True)):
        stack = EffectStack(effects=[dict(kind="pixel_sort", axis=axis)])
        layer = np.ones((32, 2050, 4), dtype=np.float32)
        wait = engine.render_picture(layer, 2050, 32, stack, 3, FRAMES, as_layer=True,
                                     fallback=lambda *_: pytest.fail("Unexpected fallback"))
        assert callable(wait) == supported
        if wait:
            np.testing.assert_array_equal(wait(), layer)


@pytest.mark.skipif(not devices(), reason="No OpenCL graphics card")
def test_cartoon_palette_rounding_on_detailed_frames(monkeypatch):
    # Tiny color errors near a half step can move the result by a whole palette level.
    stack = EffectStack(effects=[dict(kind="cartoon")])
    rng = np.random.default_rng(28)
    for frame in range(3):
        raw = rng.integers(16, 236, (1080, 1280), np.uint8)
        monkeypatch.setenv("CLIPFLOW_EFFECTS", "gpu")
        wait = engine.render_picture(raw, 1280, 720, stack, frame, 3,
                                     fallback=lambda *_: pytest.fail("Unexpected CPU fallback"))
        actual = wait()
        expected = _pack(render_stack(_layer(raw, 1280, 720), stack, frame, frame_count=3, yuv=True))
        assert np.abs(actual.astype(np.int16) - expected).max() <= 1


@pytest.mark.skipif(not devices(), reason="No OpenCL graphics card")
def test_edge_glow_preserves_empty_and_disabled_frames(raw, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "gpu")
    stack = EffectStack(effects=[dict(kind="edge_glow")])
    assert engine.adjusts(stack, WIDTH, HEIGHT, 3, FRAMES)
    assert not np.array_equal(_fast(raw, stack), raw)
    # Converting this flat frame to clipped RGB and back would change its bytes.
    flat = np.full_like(raw, 16)
    np.testing.assert_array_equal(_fast(flat, stack), flat)
    disabled = EffectStack(effects=[dict(kind="edge_glow", intensity=0)])
    np.testing.assert_array_equal(_fast(raw, disabled), raw)
    assert engine.adjusts(stack, 1920, 1080, 3, FRAMES)
    wide = EffectStack(effects=[dict(kind="edge_glow", smooth=0.02)])
    assert not engine.adjusts(wide, 1920, 1080, 3, FRAMES)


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


def test_unsafe_or_unknown_code_names_its_line(subtests):
    for code, message in (
        ("import os", "Line 1"),
        ("def p(x, y, src):\n    r, g, b = src(x, y)\n    return open(r), g, b\ndef effect(src):\n    return p(src)", "Line 3: open"),
        ("def p(x, y, src):\n    while 1:\n        r = 1\n    return r, r, r\ndef effect(src):\n    return p(src)", "Line 2"),
        ("def p(x, y, src):\n    return src.a, 0, 0\ndef effect(src):\n    return p(src)", "Line 2"),
        ("def p(x, y, src):\n    r, g, b = src(x, y)\n    for i in range(999):\n        r += 1\n    return r, g, b\n"
         "def effect(src):\n    return p(src)", "Line 3"),
    ):
        with subtests.test(code=code), pytest.raises(PixelCodeError, match=message):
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
