"""Verify premultiplied layer passes independently of decoding and encoding."""

import numpy as np
import pytest

from clipflow.core.contracts.effects.blur import BlurEffect
from clipflow.core.contracts.effects.compositing import MotionBlur
from clipflow.core.contracts.effects.effect_stack import EffectStack, MaskEffect, OpacityEffect
from clipflow.core.contracts.effects.transform import TransformEffect, TransformSample
from clipflow.core.contracts.scalar_curve import ScalarCurve, ScalarKey
from clipflow.picture.rendering.raster.stack_cpu import apply_sample, render_stack


def run(*effects):
    layer = np.ones((9, 13, 4), dtype=np.float32)
    layer[:, :, :3] *= [235, 42, 128]
    result = render_stack(layer, EffectStack(effects=effects), 0, frame_count=1)
    assert np.all(layer == [235, 42, 128, 1])
    assert result.dtype == np.float32
    return result


@pytest.mark.parametrize("feather, angle, shape", [
    (0.3, -23, "rectangle"),
])
def test_mask_agrees_with_scalar_coverage(shape, angle, feather):
    mask = MaskEffect(shape=shape, width=0.65, height=0.6, angle_deg=angle, feather=feather, invert=True)
    m = mask.sample(0, width=13, height=9)
    expected = [[m.coverage(x + 0.5, y + 0.5) for x in range(13)] for y in range(9)]
    np.testing.assert_allclose(run(mask)[:, :, 3], expected, atol=1e-6)


def test_transparent_edges_and_order():
    mask = MaskEffect(shape="linear")
    blur = BlurEffect(sigma=0.1)
    a = run(mask, blur, OpacityEffect(value=0.5))
    b = run(blur, mask, OpacityEffect(value=0.5))
    assert 0 < a[4, 7, 3] < 0.5 and b[4, 7, 3] == 0
    np.testing.assert_allclose(a[:, :, :3], a[:, :, 3:] * [235, 42, 128], atol=2e-5)
    assert not run(MaskEffect(shape="ellipse", width=0)).any()
    assert np.array_equal(run(), run(BlurEffect(), TransformEffect()))


def test_direction_and_unsupported_angles():
    mask = MaskEffect(shape="linear")

    def directional(angle):
        return run(mask, BlurEffect(sigma=0.1, angle_deg=angle, perpendicular_ratio=0))

    assert directional(0)[4, 7, 3] > 0
    assert directional(90)[4, 7, 3] == 0
    with pytest.raises(ValueError, match="axis"):
        directional(45)
    with pytest.raises(ValueError, match="sigma"):
        run(BlurEffect(sigma=1000))


def test_shutter_stays_in_segment_on_full_effect_clock():
    src = np.ones((4, 8, 4), dtype=np.float32)
    src[:, :, 0] = np.arange(8)
    ramp = ScalarCurve(keys=(ScalarKey(at=0, value=0), ScalarKey(at=1, value=1)))
    stack = EffectStack(
        effects=(TransformEffect(offset_x=ramp), OpacityEffect(value=ramp)),
        motion_blur=MotionBlur(samples=2, shutter_degrees=360),
    )
    result = render_stack(src, stack, 2, frame_count=4, segment_start=2)
    assert result[0, 6, 0] == pytest.approx(0.75)
    assert np.all(result[:, :, 3] == 0.5)


def test_transform_uses_the_same_pixel_centers_with_and_without_alpha():
    layer = np.random.default_rng(0).random((64, 80, 4), dtype=np.float32)
    layer[..., 3] = 1
    pose = TransformSample(32.7234, 17.8325, 1.25, -2, 1.2, 37)
    rgb = apply_sample(layer[..., :3], pose, frame=0)
    rgba = apply_sample(layer, pose, frame=0)
    np.testing.assert_array_equal(rgb, rgba[..., :3])
