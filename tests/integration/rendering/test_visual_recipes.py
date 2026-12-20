"""Guard public recipe identities and compare the packaged subset with a reference composition."""

import json
from pathlib import Path

import numpy as np
import pytest

from clipflow.application.editing.recipe_registry import recipe_catalog, visual_recipe
from clipflow.contracts.plan import PlanTransition
from clipflow.infrastructure.json_io import digest_json
from clipflow.rendering.compositor import composite_frame, render_transition_frame
from clipflow.rendering.stack_cpu import render_stack
from clipflow.rendering.surfaces import render_surface
from clipflow.rendering.wipes import reveal

BASELINE = json.loads((Path(__file__).parents[2] / "fixtures/visual_recipes.json").read_bytes())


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
    """Recompose the packaged subset from existing operators on a timeline-owned window."""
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


def test_builtin_inventory():
    entries = {
        key: row for group in recipe_catalog().values() for key, row in group.items() if "stack" in row
    }
    assert list(entries) == [key.replace("transition:", "recipe:") for key in BASELINE]
    for key, row in entries.items():
        assert row == BASELINE[key.replace("recipe:", "transition:")]["catalog"]


@pytest.mark.parametrize("key", BASELINE)
def test_visual_recipe_parity(key):
    original = BASELINE[key]
    lengths = [1, 2, 3, 7, original["catalog"]["frames"]]
    expanded = [visual_recipe(key, n, original["catalog"]["revision"], after_clip=0) for n in lengths]
    canonical = key.replace("transition:", "recipe:")
    assert all(item["id"] == canonical for item in expanded)
    assert expanded == [visual_recipe(canonical, n, after_clip=0) for n in lengths]
    assert digest_json([dict(item, id=key) for item in expanded]) == original["expansions"]
    for n, data in zip(lengths, expanded):
        step = PlanTransition.model_validate(data["transition"])
        if n <= 2:
            assert "warning" in data and step.mode == "cut" and step.post is None
            continue
        window = step.window(
            left_start=0, left_end=n, right_start=n, right_end=2 * n, left_tail=n, right_head=n
        )
        for yuv in (False, True):

            def read(side, pos, use_yuv=yuv):
                return frame(side, pos, use_yuv)

            for f in range(window.start, window.end):
                expected = probe(step, window, f, read, yuv)
                actual = render_transition_frame(step, window, f, read, yuv=yuv)
                assert np.isfinite(actual).all()
                np.testing.assert_array_equal(actual, expected)


def test_recipe_has_no_timeline_binding():
    from clipflow.contracts.visual_recipe import VisualRecipe
    from clipflow.rendering.compositor import render_recipe_frame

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


def test_recipe_blocks_are_validated_and_do_not_leak_edits():
    from clipflow.application.editing.recipe_registry import _load_presets

    entry = dict(id="vfx:direct", category="custom", number=1, frames=10, recipe=dict(post={"ref": "pulse"}))
    blocks = {"pulse": {"effects": [{"kind": "camera_shake"}]}}
    first = _load_presets(dict(recipes=[entry], blocks=blocks))["vfx:direct"]
    assert first.recipe.standalone
    blocks["pulse"]["effects"][0]["amplitude"] = 0.07
    changed = _load_presets(dict(recipes=[entry], blocks=blocks))["vfx:direct"]
    assert first.revision != changed.revision
    assert first.recipe != changed.recipe
    with pytest.raises(ValueError, match="reference"):
        _load_presets(dict(recipes=[entry], blocks={}))
    with pytest.raises(ValueError, match="Duplicate"):
        _load_presets(dict(recipes=[entry, entry], blocks=blocks))
