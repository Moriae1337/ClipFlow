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
requires_gpu = pytest.mark.skipif(not devices(), reason="No OpenCL graphics card")
EXAMPLES = guide()["examples"]
MODES = ["cpu", pytest.param("gpu", marks=requires_gpu)]
STACKS = {
    "fade": [dict(kind="directional_blur"), dict(kind="opacity", value=0.5)],
    "mask": [dict(kind="mask", shape="ellipse", feather=0.03)],
    "transform": [dict(kind="transform", scale=1.1, rotation_deg=3, offset_x=0.02)],
    "small": [dict(kind="transform", scale=0.6), dict(kind="opacity", value=0.5)],
    "tile": [dict(kind="motion_tile", mode="repeat", transform=dict(scale=0.5))],
    "shake": [dict(kind="camera_shake", amplitude=0.03)],
    "line": [dict(kind="directional_blur", length=0.05, angle_deg=33)],
    "zoom": [dict(kind="zoom_blur", amount=0.1)],
    "flash": [dict(kind="flash", mix=0.4, tint="#FF8040")],
    "blur": [dict(kind="blur", sigma=0.03)],
    "wide_blur": [dict(kind="blur", sigma=0.15)],
    "aberration": [dict(kind="chromatic_aberration", amount=0.04, center_y=0.2)],
}

# Wide blurs run on a reduced picture, and OpenCV rounds warp positions to 1/32 pixel.
TOLERANCE = {"wide_blur": 5, "aberration": 2}


def test_render_cases_cover_every_builtin_stack_operation():
    items = EffectStack.model_json_schema()["properties"]["effects"]["items"]
    kinds = set(items["discriminator"]["mapping"])
    covered = {effect["kind"] for stack in STACKS.values() for effect in stack}
    assert kinds == covered | {"pixel_code", "python"}


@pytest.fixture
def raw():
    picture = np.random.default_rng(4).integers(16, 235, (HEIGHT * 3 // 2 // 6, WIDTH // 6), np.uint8)
    return np.ascontiguousarray(picture.repeat(6, 0).repeat(6, 1))


def _packed_reference(raw, stack):
    layer = _layer(raw, WIDTH, HEIGHT)
    return _pack(render_stack(layer, stack, 3, frame_count=FRAMES, yuv=True))


def _fast(raw, stack, **options):
    def fallback(image, op):
        return apply_sample(image, op, frame=3, yuv=True)

    return engine.render_picture(raw, WIDTH, HEIGHT, stack, 3, FRAMES, fallback=fallback, **options)()


@pytest.mark.parametrize("mode", MODES)
def test_fast_effects_stay_within_one_level(mode, raw, monkeypatch, subtests):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", mode)
    for name in STACKS:
        with subtests.test(name=name):
            stack = EffectStack(effects=STACKS[name])
            expected = _packed_reference(raw, stack)
            difference = np.abs(_fast(raw, stack).astype(int) - expected)
            assert difference.max() <= TOLERANCE.get(name, 1)
            assert difference.mean() < 0.5


@requires_gpu
def test_device_mask_matches_partial_coverage(raw, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "gpu")
    layer = _layer(raw, WIDTH, HEIGHT)
    layer *= np.linspace(0, 1, WIDTH, dtype=np.float32)[None, :, None]
    layer[:, :20] = layer[:, 90:92] = layer[50:52] = 0
    stack = EffectStack(effects=STACKS["mask"])
    expected = render_stack(layer.copy(), stack, 3, frame_count=FRAMES, yuv=True)
    wait = engine.render_picture(layer.copy(), WIDTH, HEIGHT, stack, 3, FRAMES, as_layer=True,
                                 fallback=lambda *_: pytest.fail("Unexpected CPU fallback"))
    result = wait()
    np.testing.assert_allclose(result[..., 3], expected[..., 3], atol=1e-6)
    np.testing.assert_allclose(result, expected, atol=0.002)


@pytest.mark.parametrize("mode", MODES)
def test_motion_blur_averages_the_same_shutter_poses(mode, raw, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", mode)
    move = {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 0.4}]}
    stack = EffectStack(effects=[dict(kind="transform", offset_x=move)], motion_blur=dict(samples=4, shutter_degrees=180))
    layer = _layer(raw, WIDTH, HEIGHT)
    expected = render_stack(layer, stack, 3, frame_count=FRAMES, segment_start=2, segment_end=7, yuv=True)
    np.testing.assert_allclose(_fast(layer, stack, as_layer=True, segment=(2, 7)), expected, atol=0.6)


@pytest.mark.parametrize("code", EXAMPLES.values(), ids=EXAMPLES)
@requires_gpu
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


def test_language_operators_match_python(monkeypatch):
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
    code = EXAMPLES["red_light"]
    with pytest.raises(ValueError, match="Unknown controls"):
        PixelEffect(code=code, params={"size": 1})
    with pytest.raises(ValueError, match="radius"):
        PixelEffect(code=code, params={"radius": {"keys": [{"at": 0, "value": 0.1}, {"at": 1, "value": 0.9}]}})
    assert check_pixel_code(dict(code=code, width=64, height=64))["controls"]["radius"]["highest"] == 0.25


@requires_gpu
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
    expected = _packed_reference(raw, stack)
    assert np.abs(result.astype(int) - expected).max() <= 1
