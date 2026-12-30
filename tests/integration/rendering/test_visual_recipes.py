"""Compare timeline composition with individual visual operators."""

import numpy as np
import pytest

from clipflow.core.contracts.plan import PlanTransition
from clipflow.picture.rendering.compositor import composite_frame, render_transition_frame
from clipflow.picture.rendering.raster.draw_transitions import render_surface, reveal
from clipflow.picture.rendering.raster.stack_cpu import render_stack


def frame(side, pos, yuv):
    y, x = np.indices((54, 96), dtype=np.float32)
    x = (x + pos * 3 + side * 20) % 96
    y = (y + pos * 2) % 54
    out = np.stack((x / 96, y / 54, ((x + y) % 23) / 23, np.ones_like(x)), axis=2)
    if side:
        out[:, :, :3] = 1 - out[:, :, :3]
    if yuv:
        out[:, :, :3] = np.rint(16 + out[:, :, :3] * np.array([219, 224, 224]))
    else:
        out[:, :, 3] = 0.25 + 0.75 * ((x + y) % 9) / 8
        out[:, :, :3] *= out[:, :, 3:]
    return out


def probe(step, w, f, read, yuv):
    """Recompose each frame using the timeline window and individual operators."""
    assert not step.track_matte and not step.light_wrap and step.blend_mode == "normal"
    n = step.duration_frames
    i = f - w.start
    space = step.blend_matrix if yuv else "rgb"

    def stack(image, effects, a=0, b=None):
        return render_stack(
            image,
            effects,
            i,
            frame_count=n,
            segment_start=a,
            segment_end=b,
            yuv=yuv,
            matrix=step.blend_matrix,
        )

    left, right = w.sources(f)
    if step.mode == "cut":
        k = w.cut - w.start
        visible = (
            stack(read(0, left), step.outgoing, 0, k)
            if right is None
            else stack(read(1, right), step.incoming, k, n)
        )
        out = composite_frame([visible], space=space)
    else:
        a = stack(read(0, left), step.outgoing)
        b = stack(read(1, right), step.incoming)
        if step.wipe:
            b = reveal(b, step.wipe, i, n, space=space)
        out = (
            render_surface(a, b, step.surface, i, n, yuv=yuv)
            if step.surface
            else composite_frame([a, b], space=space)
        )
    return stack(out, step.post) if step.post and step.post.effects else out


@pytest.mark.parametrize("n", [3, 7])
@pytest.mark.parametrize("yuv", [False, True])
@pytest.mark.parametrize(
    "settings",
    [
        dict(mode="cut"),
        dict(mode="over"),
        dict(mode="over", wipe=dict(kind="linear_wipe")),
        dict(mode="over", surface=dict(kind="card_flip")),
    ],
)
def test_visual_recipe_parity(monkeypatch, settings, n, yuv):
    # Exact equality covers the order of composition. The fast engine rounds differently and has its own tests.
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "off")
    step = PlanTransition(
        after_clip=0,
        duration_frames=n,
        outgoing={"effects": [{"kind": "opacity", "value": 0.75}]},
        incoming={"effects": [{"kind": "opacity", "value": 0.5}]},
        post={"effects": [{"kind": "opacity", "value": 0.8}]},
        **settings,
    )
    window = step.preview_window(n)

    def read(side, pos):
        return frame(side, pos, yuv)

    for f in range(window.start, window.end):
        expected = probe(step, window, f, read, yuv)
        actual = render_transition_frame(step, window, f, read, yuv=yuv)
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual, expected)


def test_recipe_has_no_timeline_binding():
    from clipflow.core.contracts.effects.visual_recipe import VisualRecipe
    from clipflow.picture.rendering.compositor import render_recipe_frame

    with pytest.raises(ValueError):
        VisualRecipe(after_clip=0)
    with pytest.raises(ValueError, match="over"):
        VisualRecipe(wipe={"kind": "linear_wipe"})

    source = frame(0, 0, False)
    stack = VisualRecipe(post={"effects": [{"kind": "opacity", "value": 0.5}]})
    assert stack.standalone
    result = render_recipe_frame(stack, 2, 10, lambda side: [source][side])
    np.testing.assert_array_equal(result, render_stack(source, stack.post, 2, frame_count=10))
    wipe = VisualRecipe(mode="over", wipe={"kind": "linear_wipe"})
    inputs = [source, frame(1, 1, False)]
    for i, side in [(0, 0), (9, 1)]:
        image = render_recipe_frame(wipe, i, 10, inputs.__getitem__)
        assert np.isfinite(image).all()
        if side == 0:
            np.testing.assert_array_equal(image, source)
        else:
            np.testing.assert_array_equal(image, composite_frame(inputs))

    split = VisualRecipe(outgoing=stack.post, incoming=stack.post)
    with pytest.raises(ValueError, match="cut"):
        render_recipe_frame(split, 2, 4, inputs.__getitem__)
    for i, side in [(1, 0), (2, 1)]:
        reads = []

        def read(index, reads=reads):
            reads.append(index)
            return inputs[index]

        render_recipe_frame(split, i, 4, read, cut_frame=2)
        assert reads == [side]
