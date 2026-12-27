"""Compare the one-pass compositor with the general premultiplied compositor."""

import numpy as np
import pytest

from clipflow.core.contracts.composition import Composition
from clipflow.picture.rendering.composition_renderer import render_composition_frame
from clipflow.picture.rendering.layer_kernels import MODES, fast_layers, render_fast
from clipflow.picture.rendering.pixel.opencl import devices
from clipflow.picture.rendering.raster.stack_cpu import render_stack

WIDTH, HEIGHT = 96, 60
GRADE = {"exposure": 0.4, "contrast": 1.2, "saturation": 0.7,
         "curves": {"master": [[0, 0], [0.4, 0.5], [1, 1]], "blue": [[0, 0.1], [1, 0.9]]}}


def _plan(*layers):
    return Composition(id="shot", width=WIDTH, height=HEIGHT, fps_num=24, duration_frames=10, layers=[
        dict(id="base", source_id="base.mp4", duration_frames=10), *layers])


def _overlay(name="light", **fields):
    return dict(id=name, source_id="light.mov", duration_frames=10, **fields)


def _compare(plan, frame=4, *, blocks=1, limit=1):
    random = np.random.default_rng(7)
    rgb = random.integers(0, 256, (HEIGHT // blocks, WIDTH // blocks, 3), dtype=np.uint8)
    rgb = np.ascontiguousarray(rgb.repeat(blocks, 0).repeat(blocks, 1))
    # The overlay is smaller than the canvas, and some of its pixels are fully clear or opaque.
    pixels = random.integers(0, 256, (40, 70, 4), dtype=np.uint8)
    pixels[:10, :, 3], pixels[10:20, :, 3] = 0, 255
    if blocks > 1:
        pixels = np.ascontiguousarray(pixels[::8, ::7].repeat(8, 0).repeat(7, 1))
    mask = random.integers(0, 256, (HEIGHT, WIDTH), dtype=np.uint8)

    def read(layer, _):
        """Give every file its own picture."""
        return np.ascontiguousarray(np.roll(pixels, sum(map(ord, layer.id)) % 50, axis=1))

    def canvas(layer):
        result = np.zeros((HEIGHT, WIDTH, 4), np.float32)
        result[10:50, 13:83] = read(layer, 0) / np.float32(255)
        result[..., :3] *= result[..., 3:]
        return result

    opaque = np.concatenate((rgb, np.full_like(rgb[..., :1], 255)), axis=2) / np.float32(255)
    expected = render_composition_frame(
        plan, frame, lambda layer, _: opaque if layer.id == "base" else canvas(layer), lambda *_: mask,
        render_stack=render_stack)
    expected = np.rint(expected[..., :3] * 255).clip(0, 255)
    layers = fast_layers(plan, frame)
    actual = render_fast(rgb.tobytes(), plan, frame, layers, read, lambda *_: mask)
    actual = np.frombuffer(actual, np.uint8).reshape(rgb.shape)
    difference = np.abs(actual - expected)
    assert difference.max() <= limit
    assert difference.mean() < 0.5
    assert np.any(actual != rgb)


def test_blend_modes_match_the_general_compositor(subtests):
    for mode in sorted(MODES):
        with subtests.test(mode=mode):
            strength = {} if mode == "normal" else {"blend_strength": 0.7}
            _compare(_plan(_overlay(blend_mode=mode, opacity={"value": 0.8}, **strength)))


def test_masks_and_grades_match_in_stacking_order():
    grade = dict(id="grade", source_id="@adjustment", duration_frames=10, adjustment=True, grade=GRADE)
    _compare(_plan(
        _overlay(blend_mode="screen", mask={"mask_id": "a"}, exclude_mask={"mask_id": "b", "invert": True}),
        {**grade, "opacity": {"value": 0.6}, "mask": {"mask_id": "a", "invert": True}},
        _overlay("top", mask={"mask_id": "a"}, mask_space="layer"),
        {**grade, "id": "whole"},
    ))


@pytest.mark.parametrize("layer", [
        _overlay(effects={"effects": [{"kind": "sharpen"}]}),
        dict(id="group", source_id="@group", duration_frames=10, children=[
        dict(id="inner", source_id="@adjustment", duration_frames=10, adjustment=True, grade=GRADE)]),
    ])
def test_uncovered_layers_keep_the_general_path(layer):
    plan = _plan(layer)
    assert fast_layers(plan, 4) is None


def test_inactive_layers_return_the_original_bytes():
    plan = _plan(_overlay(opacity={"value": 0}))
    data = bytes(WIDTH * HEIGHT * 3)
    assert render_fast(data, plan, 0, fast_layers(plan, 0), None, None) is data


BACKENDS = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not devices(), reason="No OpenCL card"))]
EFFECTS = {
    "transform": [dict(kind="transform", scale=1.1, rotation_deg=2)],
    "shake": [dict(kind="camera_shake", amplitude=0.03)],
    "bloom": [dict(kind="bloom")],
    "small": [dict(kind="transform", scale=0.6)],
    "sharpen": [dict(kind="sharpen", radius=0.01, amount=0.8)],
    "zoom": [dict(kind="zoom_blur", amount=0.1)],
    "mirror": [dict(kind="mirror", angle_deg=0, center_x=0.4, amount=0.7)],
    "blur": [dict(kind="blur", sigma=0.03)],
    "partly_translated": [dict(kind="transform", scale=1.05), dict(kind="ripple"), dict(kind="vignette")],
}


@pytest.mark.parametrize("mode", BACKENDS)
def test_effects_over_the_whole_picture_match_the_general_compositor(mode, monkeypatch, subtests):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", mode)
    for name in EFFECTS:
        with subtests.test(name=name):
            _compare_adjustment(name)


def _compare_adjustment(name):
    layer = dict(id="fx", source_id="@adjustment", duration_frames=10, adjustment=True, effects={"effects": EFFECTS[name]})
    _compare(_plan(layer), blocks=6, limit=2)
    # Layers on both sides, a grade, a mask and opacity keep their order. Each finished picture is rounded once.
    # Sharpening overshoots white, and unlike the general compositor it is clipped before the next layer covers it.
    above = [] if name == "sharpen" else [_overlay("top", mask={"mask_id": "a"}, opacity={"value": 0.4})]
    _compare(_plan(
        _overlay(blend_mode="screen", opacity={"value": 0.5}),
        {**layer, "grade": GRADE, "opacity": {"value": 0.7}, "mask": {"mask_id": "a"}},
        *above,
    ), blocks=6, limit=3)


def test_motion_blur_on_an_adjustment_matches(monkeypatch):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "cpu")
    move = {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 0.4}]}
    effects = dict(effects=[dict(kind="transform", offset_x=move)], motion_blur=dict(samples=4, shutter_degrees=180))
    _compare(_plan(dict(id="fx", source_id="@adjustment", duration_frames=10, adjustment=True, effects=effects)), blocks=6, limit=2)


def test_untranslated_effects_and_the_off_switch_keep_the_general_path(monkeypatch):
    def layers(kind):
        return fast_layers(_plan(dict(
            id="fx", source_id="@adjustment", duration_frames=10, adjustment=True, effects={"effects": [dict(kind=kind)]})), 4)

    monkeypatch.setenv("CLIPFLOW_EFFECTS", "cpu")
    assert layers("ripple") is None
    assert layers("bloom")
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "off")
    assert layers("bloom") is None


@pytest.mark.parametrize("mode", BACKENDS)
def test_effects_on_titles_match_the_general_compositor(mode, monkeypatch, subtests):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", mode)
    for name in ["bloom", "mirror"]:
        with subtests.test(name=name):
            styled = _overlay(effects={"effects": EFFECTS[name]}, opacity={"value": 0.8}, mask={"mask_id": "a"})
            _compare(_plan(styled), blocks=6, limit=2)
            _compare(_plan({**styled, "mask_space": "layer", "blend_mode": "screen"}), blocks=6, limit=2)


MATTES = ("alpha", "alpha_inverted", "luma", "luma_inverted")


def test_mattes_match_the_general_compositor(subtests):
    for mode in MATTES:
        with subtests.test(mode=mode):
            matte = {"layer_id": "shape", "mode": mode, "strength": 0.6}
            shape = _overlay("shape", opacity={"value": 0.9}, mask={"mask_id": "a"})
            cut = _overlay("cut", track_matte=matte, mask={"mask_id": "a", "invert": True})
            _compare(_plan({**shape, "matte_only": True}, cut))
            _compare(_plan(cut, shape))  # The matte is also visible, above the layer that it cuts.
            grade = dict(id="grade", source_id="@adjustment", duration_frames=10, adjustment=True, grade=GRADE, track_matte=matte)
            _compare(_plan(shape, grade))


@pytest.mark.parametrize("hidden", [dict(opacity={"value": 0}), dict(start_frame=6, duration_frames=4)])
def test_hidden_mattes_match_the_general_compositor(hidden, subtests):
    for mode in MATTES:
        with subtests.test(mode=mode):
            matte = {"layer_id": "shape", "mode": mode, "strength": 0.6}
            shape = {**_overlay("shape"), **hidden}
            _compare(_plan(shape, _overlay("cut", track_matte=matte), _overlay("other", opacity={"value": 0.3})))


@pytest.mark.parametrize("spill", [
    dict(screen="green", scope="global"),
    dict(screen="blue", scope="edge", edge_width_px=2, strength=0.7),
    dict(screen="green", scope="global", protection_mask={"mask_id": "p", "invert": True}),
])
def test_spill_removal_matches_the_general_compositor(spill, subtests):
    _compare(_plan(_overlay(despill=spill, opacity={"value": 0.8})))
    for space in ("canvas", "layer"):
        with subtests.test(space=space):
            _compare(_plan(_overlay(despill=spill, mask={"mask_id": "a"}, mask_space=space)))
    _compare(_plan(_overlay("shape", matte_only=True), _overlay(despill=spill, track_matte={"layer_id": "shape"})))


def test_groups_match_the_general_compositor(monkeypatch):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "cpu")

    def group(name="group", **fields):
        children = [_overlay(name + "-a", opacity={"value": 0.7}), _overlay(name + "-b", blend_mode="screen", blend_strength=0.8),
                    _overlay(name + "-c", track_matte={"layer_id": name + "-a", "mode": "luma"}, blend_mode="multiply")]
        return dict(id=name, source_id="@group", duration_frames=10, children=children, **fields)

    _compare(_plan(group()), limit=2)
    _compare(_plan(group(opacity={"value": 0.6}, mask={"mask_id": "a"}, blend_mode="overlay")), limit=2)
    _compare(_plan(group(effects={"effects": EFFECTS["transform"]}, despill=dict(scope="global"))), blocks=6, limit=3)
    nested = group("outer")
    nested["children"].append(group("inner", opacity={"value": 0.5}))
    _compare(_plan(nested), limit=2)


def test_a_matte_file_is_read_once_per_frame():
    seen = []

    def read(layer, _):
        seen.append(layer.id)
        return np.full((HEIGHT, WIDTH, 4), 128, np.uint8)

    plan = _plan(_overlay("shape"), _overlay("a", track_matte={"layer_id": "shape"}), _overlay("b", track_matte={"layer_id": "shape"}))
    render_fast(bytes(WIDTH * HEIGHT * 3), plan, 0, fast_layers(plan, 0), read, None)
    assert sorted(seen) == ["a", "b", "shape"]
