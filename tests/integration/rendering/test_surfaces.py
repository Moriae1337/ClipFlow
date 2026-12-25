"""Exercise projected geometry on the same presentation clock as wipes."""

import numpy as np
import pytest

from clipflow.core.contracts.effects.surfaces import SURFACE_TYPES
from clipflow.core.contracts.effects.transition import Transition
from clipflow.core.contracts.effects.wipes import WIPE_TYPES
from clipflow.picture.rendering.compositor import render_transition_frame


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


def test_surface_rejects_partial_completion():
    curve = dict(keys=[dict(at=0, value=0), dict(at=1, value=0.8)])
    with pytest.raises(ValueError, match="Completion"):
        Transition(
            after_clip=0, duration_frames=7, mode="over", surface=dict(kind="card_flip", completion=curve)
        )


@pytest.mark.parametrize("surface, wipe, yuv", [
    (SURFACE_TYPES[i % len(SURFACE_TYPES)], wipe, bool(i % 2)) for i, wipe in enumerate(WIPE_TYPES[::2])
])
def test_layered_surfaces(surface, wipe, yuv):
    from clipflow.core.contracts.effects.visual_recipe import VisualRecipe
    from clipflow.picture.rendering.compositor import render_recipe_frame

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


@pytest.mark.parametrize("surface", SURFACE_TYPES[:2])
def test_closed_screen_matte_preserves_translucency(surface):
    from clipflow.core.contracts.effects.visual_recipe import VisualRecipe
    from clipflow.picture.rendering.compositor import render_recipe_frame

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
