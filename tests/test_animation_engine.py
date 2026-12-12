import numpy as np
import pytest

from clipflow.animation.edit import Change, revise, revision
from clipflow.animation.model import Animation, Effect, catalog
from clipflow.rendering.animation import apply_animation


def chart():
    img = np.random.default_rng(1337).random((48, 64, 3), dtype=np.float32)
    img[:10, :10] = (1, 0, 0)
    return img


@pytest.mark.parametrize("kind", catalog())
def test_operation(kind):
    params = {"opacity": {"value": .5}, "transform": {"rotation_deg": 10}, "grade": {"exposure": -1},
              "hue": {"degrees": 90}, "rgb_split": {"offset_x": .03}, "sharpen": {"radius": .03}}
    e = Effect(id="hit", kind=kind, params=params.get(kind, {}))
    plan = Animation(video="source.mp4", frames=6, effects=(e,))
    bypass = revise(plan, [Change(op="update", id="hit", fields={"enabled": False})])
    image = chart()
    baseline = apply_animation(image, bypass, 2)
    active = apply_animation(image, plan, 2)
    assert active.dtype == np.float32 and active.shape == image.shape
    assert active.min() >= 0 and active.max() <= 1
    assert np.array_equal(baseline, chart())
    assert np.array_equal(active, apply_animation(image, plan, 2))
    change = float(abs(active - baseline).max())
    print(kind, change)
    assert change > 1 / 255


@pytest.mark.parametrize("shape", ["rectangle", "ellipse", "linear"])
def test_scoped_mask(shape):
    e = Effect(id="hit", kind="invert", start=1, end=2,
               mask={"shape": shape, "width": .5, "angle_deg": 90, "feather": .1, "invert": True})
    plan = Animation(video="source.mp4", frames=3, effects=(e,))
    image = chart()
    mask = e.mask.sample(0, width=64, height=48)
    weights = np.array([[mask.coverage(x + .5, y + .5) for x in range(64)] for y in range(48)])
    for i in (0, 2):
        np.testing.assert_array_equal(apply_animation(image, plan, i), image)
    np.testing.assert_allclose(apply_animation(image, plan, 1), image + (1 - 2 * image) * weights[..., None],
                               atol=1e-6)


def test_revision_order_curve_and_reset():
    plan = Animation(video="v.mp4", frames=30, effects=[{"id": "a", "kind": "grade",
                                                        "params": {"contrast": .8, "exposure": -.5}}])
    edited = revise(plan, [
        Change(op="add", id="b", fields={"kind": "invert"}),
        Change(op="update", id="a", fields={"params": {"exposure": None, "saturation": {
            "keys": [{"at": 0, "value": 0}, {"at": 1, "value": 2}]}}}),
        Change(op="move", id="b", index=0),
    ])
    assert revision(edited) != revision(plan)
    restored = Animation.model_validate_json(edited.model_dump_json())
    assert revision(edited) == revision(restored)
    assert [e.id for e in restored.effects] == ["b", "a"]
    assert restored.sample(15)[1]["params"] == {"contrast": .8, "exposure": 0, "saturation": 1}
    assert plan.sample(0)[0]["params"]["exposure"] == -.5
    with pytest.raises(ValueError):
        revise(plan, [Change(op="remove", id="a"), Change(op="move", id="bad", index=0)])
    assert plan.effects[0].id == "a"


@pytest.mark.parametrize("fields", [{"kind": "bad"}, {"kind": "flash", "params": {"evil": .1}},
                                    {"kind": "opacity", "params": {"value": 1.1}},
                                    {"kind": "invert", "tint": "#00FF00"}, {"kind": "glow", "start": 30},
                                    {"kind": "grade", "mix": True}, {"kind": "invert", "end": 31}])
def test_invalid_parameters(fields):
    with pytest.raises(ValueError):
        Animation(video="v.mp4", frames=30, effects=[{"id": "a", **fields}])
