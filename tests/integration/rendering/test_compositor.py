"""Check source-over arithmetic, input ownership and transition sampling."""

import numpy as np
import pytest

from clipflow.core.contracts.effects.transition import Transition
from clipflow.picture.rendering.compositor import composite_frame, render_transition_frame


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


def window(step, **handles):
    return step.window(left_start=0, left_end=10, right_start=10, right_end=20, **handles)


@pytest.mark.parametrize(
    "matrix,red,green,yellow",
    [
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
