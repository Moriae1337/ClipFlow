"""Exercise projected geometry on the same presentation clock as wipes."""

import numpy as np
import pytest

from clipflow.contracts.surfaces import SURFACE_TYPES, Slide
from clipflow.contracts.transition import Transition
from clipflow.contracts.wipes import WIPE_TYPES, GradientWipe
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
    with pytest.raises(ValueError, match="require mode"):
        Transition(
            after_clip=0, duration_frames=3, mode="cut", surface=model(), wipe=dict(kind="linear_wipe")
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


@pytest.mark.parametrize("surface", SURFACE_TYPES)
@pytest.mark.parametrize("wipe", WIPE_TYPES)
@pytest.mark.parametrize("yuv", [False, True])
def test_layered_surfaces(surface, wipe, yuv):
    from clipflow.contracts.visual_recipe import VisualRecipe
    from clipflow.rendering.compositor import render_recipe_frame

    colors = [[50, 104, 196, 1], [171, 87, 49, 1]] if yuv else [[0.8, 0.2, 0.1, 1], [0.1, 0.8, 0.7, 1]]
    inputs = np.broadcast_to(np.float32(colors)[:, None, None, :], (2, 13, 23, 4)).copy()
    original = inputs.copy()
    args = dict(mode="over", surface=surface(), wipe=wipe())
    simple = VisualRecipe(**args)
    combined = VisualRecipe(
        **args, track_matte=dict(mode="luma", noise={}), light_wrap=dict(radius=0.1),
        blend_mode="screen", blend_strength=0.5, blend_matrix="bt709",
    )
    for i, side in [(0, 0), (6, 1)]:
        result = render_recipe_frame(simple, i, 7, inputs.__getitem__, yuv=yuv)
        np.testing.assert_array_equal(result, inputs[side])
    for i in range(7):
        result = render_recipe_frame(
            combined, i, 7, inputs.__getitem__, matte=np.full((13, 23), 0.65, np.float32), yuv=yuv
        )
        assert np.isfinite(result).all() and result.dtype == np.float32
        np.testing.assert_allclose(result[..., 3], 1, atol=2e-6)
    np.testing.assert_array_equal(original, inputs)


@pytest.mark.parametrize("mode", ["push", "cover", "reveal", "strips", "split_open", "split_close"])
def test_slide_mask_is_in_screen_coordinates(mode):
    from clipflow.rendering.surfaces import surface_layers

    a = np.ones((11, 13, 4), np.float32)
    b = a.copy()
    b[..., 0] = 0
    op = Slide(mode=mode, reverse=True, axis="y")
    base, front = surface_layers(a, b, op, 2, 5, yuv=False)
    mask = np.zeros((11, 13), np.float32)
    mask[:, 6:] = 1
    step = Transition(
        after_clip=0, duration_frames=5, mode="over", surface=op, shortage="hold",
        track_matte=dict(mode="alpha", asset_path="test.png"),
    )
    window = step.window(left_start=0, left_end=4, right_start=4, right_end=8)
    actual = render_transition_frame(step, window, 4, lambda side, pos: (a, b)[side], matte=mask)
    expected = render_surface(a, b, op, 2, 5, yuv=False)
    expected[:, :6] = a[:, :6]
    np.testing.assert_array_equal(actual, expected)
    assert front[..., 3].any() and base[..., 3].all()


@pytest.mark.parametrize("surface", SURFACE_TYPES)
def test_closed_screen_matte_preserves_translucency(surface):
    from clipflow.contracts.visual_recipe import VisualRecipe
    from clipflow.rendering.compositor import render_recipe_frame

    a = np.full((19, 31, 4), 0.35, np.float32)
    b = np.ones_like(a)
    recipe = VisualRecipe(mode="over", surface=surface(), track_matte=dict(noise={}, mode="luma"))
    mask = np.zeros(a.shape[:2], np.float32)

    def render(frame, second):
        return render_recipe_frame(recipe, frame, 11, (a, second).__getitem__, matte=mask)

    for frame in (2, 5, 8):
        out = render(frame, b)
        np.testing.assert_array_equal(out, render(frame, b * 0))
        assert out[..., 3].max() < 0.6
        assert np.all(out[..., :3] <= out[..., 3:] + 1e-6)
