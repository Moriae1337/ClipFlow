"""Check source-over arithmetic, input ownership and transition sampling."""

import numpy as np
import pytest

from clipflow.contracts.transition import Transition
from clipflow.rendering.compositor import composite_frame, render_transition_frame


def pixel(*channels):
    return np.array([[channels]], dtype=np.float32)


def test_three_layers_bottom_to_top():
    red = pixel(0.5, 0, 0, 0.5)
    green = pixel(0, 0.5, 0, 0.5)
    blue = pixel(0, 0, 0.25, 0.25)
    for layer in (red, green, blue):
        layer.flags.writeable = False
    result = composite_frame(iter((red, green, blue)))
    np.testing.assert_allclose(result, pixel(0.1875, 0.375, 0.25, 0.8125), atol=1e-6)
    np.testing.assert_allclose(
        composite_frame([red, blue, green]), pixel(0.1875, 0.5, 0.125, 0.8125), atol=1e-6
    )
    assert not np.shares_memory(result, red)


def test_transparent_opaque_and_single_layer():
    base = pixel(240, 100, 64, 1)
    blank = pixel(0, 0, 0, 0)
    assert np.array_equal(composite_frame([base, blank]), base)
    assert np.array_equal(composite_frame([blank, base]), base)
    assert not np.shares_memory(composite_frame([base]), base)
    assert np.array_equal(composite_frame([base, pixel(0, 0, 0, 1.000001)]), pixel(0, 0, 0, 1))


@pytest.mark.parametrize(
    "layers",
    [
        [],
        [None],
        [np.ones((3, 3, 4))],
        [np.ones((2, 2, 3), dtype=np.float32)],
        [np.empty((0, 1, 4), dtype=np.float32)],
        [pixel(0, 0, 0, 1), np.ones((2, 2, 4), dtype=np.float32)],
        [pixel(0, 0, 0, -0.1)],
        [pixel(0, 0, 0, 1.1)],
        [pixel(float("nan"), 0, 0, 1)],
        [pixel(0, 0, 0, float("inf"))],
    ],
)
def test_invalid_layers(layers):
    with pytest.raises(ValueError):
        composite_frame(layers)


def window(step, **handles):
    return step.window(left_start=0, left_end=10, right_start=10, right_end=20, **handles)


def test_cut_reads_visible_layer_only():
    step = Transition(after_clip=2, duration_frames=4)
    calls = []

    def read(index, pos):
        calls.append((index, pos))
        return pixel(0, 0, 0, 1)

    for i in [9, 10]:
        render_transition_frame(step, window(step), i, read)
    assert calls == [(2, 9), (3, 10)]


def test_shifted_beat_partial_hold_and_blending():
    step = Transition(
        after_clip=2,
        duration_frames=6,
        mode="over",
        shortage="hold",
        incoming={"effects": [{"kind": "opacity", "value": 0.25}]},
    )
    w = window(step, beat_frame=11, left_tail=1, right_head=1)
    calls = []

    def read(index, pos):
        calls.append((index, pos))
        return pixel(1, 0, 0, 1) if index == 2 else pixel(0, 1, 0, 1)

    for i in [8, 13]:
        assert np.array_equal(render_transition_frame(step, w, i, read), pixel(0.75, 0.25, 0, 1))
    assert calls == [(2, 8), (3, 9), (2, 10), (3, 13)]


def test_invalid_windows_fail_before_read():
    step = Transition(after_clip=0, duration_frames=4)

    def fail(*args):
        pytest.fail("Unexpected source read")

    with pytest.raises(ValueError, match="outside"):
        render_transition_frame(step, window(step), 12, fail)
    with pytest.raises(ValueError, match="duration"):
        render_transition_frame(step, window(Transition(after_clip=0, duration_frames=5)), 10, fail)


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("screen", (0.78125, 0.91, 0.8125)),
        ("add", (0.875, 1, 1)),
        ("multiply", (0.09375, 0.48, 0.1875)),
        ("overlay", (0.1875, 0.82, 0.625)),
        ("soft_light", (0.234375, 0.72, 0.65625)),
        ("difference", (0.625, 0.11, 0.5)),
        ("lighten", (0.75, 0.75, 0.75)),
        ("darken", (0.125, 0.64, 0.25)),
    ],
)
def test_opaque_rgb_modes(mode, expected):
    base = pixel(0.125, 0.64, 0.75, 1)
    top = pixel(0.75, 0.75, 0.25, 1)
    np.testing.assert_allclose(composite_frame([base, top], blend_mode=mode), pixel(*expected, 1), atol=1e-6)


def test_blend_only_changes_overlap():
    base, top = pixel(0.1, 0.1, 0.1, 0.5), pixel(0.2, 0.2, 0.2, 0.25)
    base.flags.writeable = top.flags.writeable = False
    np.testing.assert_allclose(
        composite_frame([base, top], blend_mode="multiply"), pixel(0.195, 0.195, 0.195, 0.625)
    )
    blank = pixel(0, 0, 0, 0)
    for layers, expected in [([blank, top], top), ([base, blank], base)]:
        np.testing.assert_array_equal(composite_frame(layers, blend_mode="screen"), expected)


@pytest.mark.parametrize(
    "matrix,red,green,yellow",
    [
        ("bt601", (81.481, 90.20316, 240), (144.553, 53.79684, 34.21398), (210.034, 16, 146.21398)),
        ("bt709", (62.5594, 102.33585, 240), (172.6288, 41.66415, 26.26975), (219.1882, 16, 138.26975)),
    ],
)
def test_blend_limited_yuv(matrix, red, green, yellow):
    step = Transition(
        after_clip=0,
        duration_frames=1,
        mode="over",
        shortage="hold",
        blend_mode="screen",
        blend_matrix=matrix,
    )

    def read(i, pos):
        return pixel(*(green if i else red), 1)

    out = render_transition_frame(step, window(step), 10, read, yuv=True)
    np.testing.assert_allclose(out, pixel(*yellow, 1), atol=0.001)


def test_animated_blend_and_mask():
    strength = {
        "keys": [
            {"at": 0, "value": 0, "outgoing": {"value": 0}},
            {"at": 1, "value": 1, "incoming": {"value": 1}},
        ]
    }
    step = Transition(
        after_clip=0,
        duration_frames=4,
        mode="over",
        shortage="hold",
        blend_mode="multiply",
        blend_strength=strength,
        incoming={"effects": [{"kind": "mask", "shape": "linear"}]},
    )
    assert Transition.model_validate_json(step.model_dump_json()) == step

    def read(i, pos):
        return np.repeat(pixel(0.5, 0.5, 0.5, 1), 2, axis=1)

    w = window(step)
    for i in (8, 9, 11):
        t = (i - 8) / 4
        out = render_transition_frame(step, w, i, read)
        np.testing.assert_allclose(out[0, :, 0], [0.5 - 0.25 * t * t * (3 - 2 * t), 0.5])


def test_blending_rejects_cut_and_overshoot():
    with pytest.raises(ValueError, match="over"):
        Transition(after_clip=0, duration_frames=2, blend_mode="screen")
    curve = {"keys": [{"at": 0, "value": 0, "outgoing": {"value": 4}}, {"at": 1, "value": 0}]}
    step = Transition(
        after_clip=0, duration_frames=2, mode="over", shortage="hold", blend_mode="add", blend_strength=curve
    )
    with pytest.raises(ValueError, match="blend_strength"):
        render_transition_frame(step, window(step), 10, lambda *_: pytest.fail("Unexpected read"))


def test_matte_gates_premultiplied_incoming_before_blend():
    curve = {"keys": [{"at": 0, "value": 1}, {"at": 0.5, "value": 0}, {"at": 1, "value": 0}]}
    step = Transition(
        after_clip=0,
        duration_frames=2,
        mode="over",
        shortage="hold",
        incoming={"effects": [{"kind": "opacity", "value": 0.5}]},
        blend_mode="multiply",
        track_matte={"asset_path": "gate.png", "mode": "alpha", "strength": curve},
    )

    def read(index, pos):
        return pixel(0.8, 0.8, 0.8, 1) if index else pixel(0.5, 0.5, 0.5, 1)

    w = window(step)
    gate = np.array([[0.5]], np.float32)
    for frame, expected in [(9, 0.475), (10, 0.45)]:
        np.testing.assert_allclose(
            render_transition_frame(step, w, frame, read, matte=gate), pixel(expected, expected, expected, 1)
        )
    with pytest.raises(ValueError, match="coverage"):
        render_transition_frame(step, w, 9, read)


def test_matte_validation():
    matte = dict(mode="alpha", asset_path="mask.png")
    with pytest.raises(ValueError, match="over"):
        Transition(after_clip=0, duration_frames=1, track_matte=matte)
    for bad in (dict(start_frame=1), dict(strength=1.1), dict(mode="blue")):
        with pytest.raises(ValueError):
            Transition(after_clip=0, duration_frames=1, mode="over", track_matte={**matte, **bad})
