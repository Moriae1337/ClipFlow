"""Exercise projected geometry on the same presentation clock as wipes."""

import numpy as np
import pytest

from clipflow.contracts.surfaces import SURFACE_TYPES, Slide
from clipflow.contracts.transition import Transition
from clipflow.contracts.wipes import GradientWipe
from clipflow.rendering.compositor import render_transition_frame
from clipflow.rendering.surfaces import render_surface
from clipflow.rendering.wipes import reveal


@pytest.mark.parametrize("model", SURFACE_TYPES)
def test_surface_clock_and_alpha(model):
    step = Transition(after_clip=0, duration_frames=5, mode="over", surface=model(), shortage="hold")
    assert Transition.model_validate_json(step.model_dump_json()) == step
    window = step.window(left_start=0, left_end=3, right_start=3, right_end=7)
    a = np.zeros((13, 23, 4), np.float32)
    a[..., 0] = a[..., 3] = 1
    b = a[..., [2, 1, 0, 3]].copy()

    def draw(f):
        return render_transition_frame(step, window, f, lambda i, pos: (a, b)[i])

    np.testing.assert_array_equal(draw(1), a)
    np.testing.assert_array_equal(draw(5), b)
    for f in [3, 4, 2]:
        mid = draw(f)
        assert np.isfinite(mid).all() and mid.min() >= 0 and mid.max() <= 1.00001
        np.testing.assert_allclose(mid[..., 3], 1, atol=2e-6)
    with pytest.raises(ValueError, match="plain over"):
        Transition(
            after_clip=0, duration_frames=3, mode="over", surface=model(), wipe=dict(kind="linear_wipe")
        )


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("push", [2, 3, 4, 5]),
        ("cover", [0, 1, 4, 5]),
        ("reveal", [2, 3, 6, 7]),
        ("split_open", [1, 5, 6, 2]),
        ("split_close", [5, 1, 2, 6]),
        ("strips", [2, 3, 4, 5]),
    ],
)
def test_slide_layout(mode, expected):
    a = np.broadcast_to(np.arange(4, dtype=np.float32)[:, None, None], (4, 2, 4)) / 8
    op = Slide(mode=mode, axis="y", strips=2 if mode == "strips" else None)
    out = render_surface(a, a + 0.5, op, 1, 3, yuv=False)
    np.testing.assert_array_equal(out[:, 0, 3] * 8, expected)
    if mode == "strips":
        np.testing.assert_array_equal(out[:, 1, 3] * 8, [6, 7, 0, 1])


def test_post_blurs_across_slide_boundary():
    step = Transition(
        after_clip=0, duration_frames=3, mode="over", shortage="hold",
        surface=dict(kind="slide"), post=dict(effects=[dict(kind="directional_blur", length=0.5)]),
    )
    win = step.window(left_start=0, left_end=2, right_start=2, right_end=4)
    a = np.ones((16, 16, 4), np.float32)
    a[..., :3] = 0
    out = render_transition_frame(step, win, 2, lambda i, pos: np.ones_like(a) if i else a)
    assert 0 < out[8, 7, 0] < out[8, 8, 0] < 1


def test_post_shake_is_seekable():
    step = Transition(
        after_clip=0, duration_frames=5,
        post=dict(effects=[dict(kind="camera_shake", seed=0, amplitude=0.3)]),
    )
    win = step.window(left_start=0, left_end=3, right_start=3, right_end=7)
    a = np.broadcast_to(np.linspace(0, 1, 17, dtype=np.float32)[None, :, None], (19, 17, 4))

    def draw(f):
        return render_transition_frame(step, win, f, lambda i, pos: a)

    mid = draw(3)
    assert not np.array_equal(mid, a)
    draw(1)
    np.testing.assert_array_equal(draw(3), mid)


def test_cube_seam_without_perspective():
    step = Transition(
        after_clip=0,
        duration_frames=3,
        mode="over",
        shortage="hold",
        surface=dict(kind="cube_rotation", perspective=0, shade=0),
    )
    window = step.window(left_start=0, left_end=2, right_start=2, right_end=4)
    a = np.zeros((11, 17, 4), np.float32)
    a[..., 3] = 1
    b = np.ones_like(a)
    out = render_transition_frame(step, window, 2, lambda i, pos: (a, b)[i])
    np.testing.assert_allclose(out[5, [1, 8, 15], 0], [0, 0.5, 1], atol=1e-6)


def test_gradient_luma_preserves_coverage():
    layer = np.full((2, 4, 4), 0.5, np.float32)
    layer[:, :2, :3] = 0
    out = reveal(layer, GradientWipe(source="incoming", feather=0), 1, 3)
    np.testing.assert_array_equal(out[:, :2], layer[:, :2])
    np.testing.assert_array_equal(out[:, 2:], 0)


def test_surface_rejects_partial_completion():
    curve = dict(keys=[dict(at=0, value=0), dict(at=1, value=0.8)])
    with pytest.raises(ValueError, match="Completion"):
        Transition(
            after_clip=0, duration_frames=7, mode="over", surface=dict(kind="card_flip", completion=curve)
        )
