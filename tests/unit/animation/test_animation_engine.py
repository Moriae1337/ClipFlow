import numpy as np
import pytest

from clipflow.core.contracts.animation import Animation, Effect, catalog
from clipflow.picture.animation.edit import Change, revise, revision
from clipflow.picture.rendering.animation_video import apply_animation


def chart():
    img = np.random.default_rng(1337).random((48, 64, 3), dtype=np.float32)
    img[:10, :10] = (1, 0, 0)
    return img


def test_tracked_mask_intersects_geometry_and_mix():
    effect = Effect(id="paint", kind="invert", mix=.5, mask_ref={"track_id": "panel"},
                    mask={"shape": "rectangle", "center_x": .25, "width": .5})
    plan = Animation(video="object.mp4", frames=1, effects=(effect,))
    restored = Animation.model_validate_json(plan.model_dump_json())
    assert restored == plan
    assert "mask_ref" not in Effect(id="plain", kind="invert").model_dump()
    image = np.zeros((1, 4, 3), np.float32)
    with pytest.raises(ValueError, match="Missing mask track"):
        apply_animation(image, restored, 0)
    with pytest.raises(ValueError, match="uint8"):
        apply_animation(image, restored, 0, tracked_masks={"panel": np.zeros((1, 3), np.uint8)})
    masks = {"panel": np.array([[255, 128, 255, 0]], np.uint8)}
    result = apply_animation(image, restored, 0, tracked_masks=masks)
    np.testing.assert_allclose(result[0, :, 0], [.5, 64 / 255, 0, 0])


def test_operation(subtests):
    params = {"opacity": {"value": .5}, "transform": {"rotation_deg": 10}, "grade": {"exposure": -1},
              "hue": {"degrees": 90}, "rgb_split": {"offset_x": .03}, "sharpen": {"radius": .03},
              "selective": {"hue_shift": 120}}
    for kind in list(catalog())[::4]:
        with subtests.test(kind=kind):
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
            assert change > 1 / 255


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


def test_frame_keys():
    plan = Animation(video="v.mp4", frames=40, rate={"numerator": 30000, "denominator": 1001},
                     effects=[{"id": "z", "kind": "transform", "start": 5, "end": 35,
                               "mask": {"shape": "ellipse"}, "params": {"rotation_deg": 7}}])

    def key(frame, op="key", parameter="scale", **kwargs):
        return Change(op=op, id="z", key={"parameter": parameter, "frame": frame, **kwargs})

    result = revise(plan, [key(15, value=2, ease="smooth"), key(0, ease="smooth"),
                           key(10, parameter="mask.center_x", value=.4)])
    for i in range(30):
        t = 1 - abs(2 * i / 30 - 1)
        row = result.sample(5+i)[0]
        assert row["params"]["scale"] == pytest.approx(1 + t*t*(3 - 2*t), abs=1e-9)
        assert row["params"]["rotation_deg"] == 7
    assert result.effects[0].mask.center_x.value_at(1/3) == .4
    assert len(revise(result, [key(15, "unkey")]).effects[0].params["scale"].keys) == 2
    with pytest.raises(ValueError):
        revise(result, [key(0, "unkey")])
    with pytest.raises(ValueError):
        revise(result, [key(31, value=1)])
