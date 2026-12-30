from io import BytesIO

import numpy as np
import pytest

from clipflow.core.contracts.animation import Animation, Effect, catalog
from clipflow.picture.animation.snapshots import revision
from clipflow.picture.rendering.animation_video import _render_frames, apply_animation


def chart():
    img = np.random.default_rng(1337).random((48, 64, 3), dtype=np.float32)
    img[:10, :10] = (1, 0, 0)
    return img


def test_master_preserves_16_bit_samples_and_stops_at_the_first_short_frame():
    dim = Effect(id="dim", kind="opacity", params={"value": .5}, start=1, end=2)
    plan = Animation(video="master.mkv", frames=3, effects=[dim])
    pixels = np.array([0, 1, 32767, 32768, 65534, 65535], dtype="<u2")
    source = BytesIO(pixels.tobytes() * 2 + b"short")
    output = BytesIO()
    with pytest.raises(ValueError, match="output frame 2 of 3"):
        _render_frames(source, output, plan, 2, 1, pixels.dtype)
    assert output.getvalue() == pixels.tobytes() + np.rint(pixels / 2).astype("<u2").tobytes()


def test_tracked_mask_intersects_geometry_and_mix():
    effect = Effect(id="paint", kind="flash", mix=.5, mask_ref={"track_id": "panel"},
                    mask={"shape": "rectangle", "center_x": .25, "width": .5})
    plan = Animation(video="object.mp4", frames=1, effects=(effect,))
    restored = Animation.model_validate_json(plan.model_dump_json())
    assert restored == plan
    assert "mask_ref" not in Effect(id="plain", kind="flash").model_dump()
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
              "selective": {"hue_shift": 120}}
    for kind in catalog():
        with subtests.test(kind=kind):
            e = Effect(id="hit", kind=kind, params=params.get(kind, {}))
            plan = Animation(video="source.mp4", frames=6, effects=(e,))
            bypass = plan.model_copy(update={"effects": (e.model_copy(update={"enabled": False}),)})
            image = chart()
            baseline = apply_animation(image, bypass, 2)
            active = apply_animation(image, plan, 2)
            assert active.dtype == np.float32 and active.shape == image.shape
            assert active.min() >= 0 and active.max() <= 1
            assert np.array_equal(baseline, chart())
            assert np.array_equal(active, apply_animation(image, plan, 2))
            change = float(abs(active - baseline).max())
            assert change > 1 / 255


def test_revision_roundtrip():
    plan = Animation(video="v.mp4", frames=30, effects=[{"id": "a", "kind": "grade",
                                                        "params": {"contrast": .8, "exposure": -.5}}])
    restored = Animation.model_validate_json(plan.model_dump_json())
    assert revision(restored) == revision(plan)
    assert revision(plan) != revision(Animation(video="v.mp4", frames=30))
