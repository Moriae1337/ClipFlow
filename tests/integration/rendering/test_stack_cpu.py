"""Verify premultiplied layer passes independently of decoding and encoding."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import (
    BlurEffect,
    EffectStack,
    MaskEffect,
    OpacityEffect,
    TransformEffect,
)
from clipflow.contracts.layer_effects import MotionBlur
from clipflow.contracts.scalar_curve import ScalarCurve, ScalarKey
from clipflow.rendering.stack_cpu import render_stack


def run(*effects):
    layer = np.ones((9, 13, 4), dtype=np.float32)
    layer[:, :, :3] *= [235, 42, 128]
    result = render_stack(layer, EffectStack(effects=effects), 0, frame_count=1)
    assert np.all(layer == [235, 42, 128, 1])
    assert result.dtype == np.float32
    return result


def test_background_blur_keeps_opaque_alpha_in_compositor_range():
    layer = np.ones((360, 640, 4), dtype=np.float32)
    stack = EffectStack(effects=[BlurEffect(sigma=0.014)])
    result = render_stack(layer, stack, 0, frame_count=1)
    assert result[..., 3].max() <= 1
    np.testing.assert_allclose(result[..., 3], 1, atol=1e-6)


@pytest.mark.parametrize("shape", ["linear", "ellipse", "rectangle"])
@pytest.mark.parametrize("angle", [0, 90, -23])
@pytest.mark.parametrize("feather", [0, 0.03, 0.3])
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


@pytest.mark.parametrize(
    "args",
    [
        {"frame": True},
        {"frame": -1},
        {"frame_count": 0},
        {"segment_end": 0},
        {"segment_start": 1},
        {"segment_end": 3},
    ],
)
def test_invalid_positions(args):
    with pytest.raises(ValueError):
        render_stack(
            np.ones((2, 2, 4), dtype=np.float32), EffectStack(), **{"frame": 0, "frame_count": 2, **args}
        )


@pytest.mark.parametrize(
    "source",
    [np.zeros((1, 2, 3), dtype=np.float32), np.zeros((1, 2, 4)), np.zeros((0, 1, 4), dtype=np.float32)],
)
def test_invalid_layers(source):
    with pytest.raises(ValueError, match="float32"):
        render_stack(source, EffectStack(), 0, frame_count=1)


def test_sharpen_preserves_flat_color_across_soft_mask():
    mask = MaskEffect(shape="linear", feather=0.5)
    masked = run(mask)
    out = run(mask, {"kind": "sharpen", "radius": 0.05, "amount": 3})
    np.testing.assert_array_equal(out[..., 3], masked[..., 3])
    np.testing.assert_allclose(out[..., :3], masked[..., :3], atol=0.0002)


def test_sharpen_gain_and_radius_curves():
    def curve(a, b):
        return {
            "keys": [
                {"at": 0, "value": a, "outgoing": {"value": a}},
                {"at": 1, "value": b, "incoming": {"value": b}},
            ]
        }

    stack = EffectStack(effects=[dict(kind="sharpen", radius=curve(0.002, 0.04), amount=curve(0, 2))])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    src = np.ones((32, 48, 4), np.float32)
    src[:, :24, 0] = 80
    src[:, 24:, 0] = 160
    np.testing.assert_array_equal(render_stack(src, stack, 0, frame_count=4), src)
    out = render_stack(src, stack, 3, frame_count=4)
    assert out[10, 23, 0] < 80 and out[10, 24, 0] > 160
    assert src[10, 23, 0] == 80
    (sample,) = stack.sample(0.75, width=48, height=32)
    assert sample.radius == pytest.approx(0.0340625)
    assert sample.amount == pytest.approx(1.6875)


def test_sharpen_bounds():
    for params in (dict(radius=0), dict(amount=4.1), dict(radius=float("nan"))):
        with pytest.raises(ValueError):
            EffectStack(effects=[dict(kind="sharpen", **params)])
    radius = {"keys": [{"at": 0, "value": 0.01, "outgoing": {"value": -1}}, {"at": 1, "value": 0.01}]}
    stack = EffectStack(effects=[dict(kind="sharpen", radius=radius)])
    with pytest.raises(ValueError, match="radius"):
        stack.sample(0.5, width=32, height=32)


def test_lens_aperture_rotation_and_alpha():
    layer = np.zeros((161, 181, 4), np.float32)
    layer[80, 90] = (1, 0.5, 0, 1)
    rotation = {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 180}]}
    op = dict(kind="camera_lens_blur", blades=3, radius=0.05, rotation_deg=rotation)
    stack = EffectStack(effects=[op])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    right = render_stack(layer, stack, 0, frame_count=2)
    down = render_stack(layer, stack, 1, frame_count=2)
    assert right[80, 96, 3] > 0.005 and right[80, 84, 3] < 1e-6
    assert down[86, 90, 3] > 0.005 and down[74, 90, 3] < 1e-6
    assert right[..., 3].sum() == pytest.approx(1, abs=1e-5)
    np.testing.assert_allclose(right[..., 0], right[..., 3], atol=1e-6)


def test_lens_mask_order_and_zero():
    layer = np.ones((80, 100, 4), np.float32)
    mask = MaskEffect(shape="linear")
    disk = {"kind": "camera_lens_blur"}
    a = render_stack(layer, EffectStack(effects=[mask, disk]), 0, frame_count=1)
    b = render_stack(layer, EffectStack(effects=[disk, mask]), 0, frame_count=1)
    assert 0 < a[40, 50, 3] < 1 and b[40, 50, 3] == 0
    np.testing.assert_array_equal(
        render_stack(a, EffectStack(effects=[dict(disk, radius=0)]), 0, frame_count=1), a
    )


def test_lens_controls_and_overshoot():
    for args in (dict(radius=-0.1), dict(blades=1), dict(blades=True), dict(blades=13)):
        with pytest.raises(ValueError):
            EffectStack(effects=[dict(kind="camera_lens_blur", **args)])
    radius = {"keys": [{"at": 0, "value": 0, "outgoing": {"value": 0.2}}, {"at": 1, "value": 0}]}
    stack = EffectStack(effects=[dict(kind="camera_lens_blur", radius=radius)])
    with pytest.raises(ValueError, match="radius"):
        stack.sample(0.5, width=32, height=32)


def test_compound_luma_uses_straight_signal_and_intermediate_sigma():
    layer = np.ones((80, 80, 4), np.float32)
    layer[..., 0] = 125.5
    layer[:, :20, 0] = 16
    layer[:, 60:, 0] = 235
    layer[:, [10, 40, 70], 1] = 230
    layer *= 0.5

    def apply(**op):
        return render_stack(layer, EffectStack(effects=[op]), 0, frame_count=1)

    half = apply(kind="blur", sigma=0.025)
    full = apply(kind="blur", sigma=0.05)
    out = apply(kind="compound_blur", max_sigma=0.05)
    inverse = apply(kind="compound_blur", max_sigma=0.05, blur_map="inverted_luma")
    np.testing.assert_array_equal(out[:, :20], layer[:, :20])
    np.testing.assert_allclose(out[:, 20:60], half[:, 20:60])
    np.testing.assert_allclose(out[:, 60:], full[:, 60:])
    np.testing.assert_array_equal(inverse[:, 60:], layer[:, 60:])
    np.testing.assert_allclose(inverse[:, :20], full[:, :20])
    assert abs(out[40, 40, 1] - 0.5 * (layer[40, 40, 1] + full[40, 40, 1])) > 1


def test_compound_map_curves_and_zero():
    layer = np.zeros((80, 80, 4), np.float32)
    layer[40, 40] = (100, 128, 128, 1)
    ramp = {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 1}]}
    sigma = {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 0.05}]}
    op = dict(
        kind="compound_blur", max_sigma=sigma, blur_map=dict(shape="linear", center_x=ramp, feather=0.1)
    )
    stack = EffectStack(effects=[op])
    assert stack == EffectStack.model_validate_json(stack.model_dump_json())
    np.testing.assert_array_equal(render_stack(layer, stack, 0, frame_count=2), layer)
    out = render_stack(layer, stack, 1, frame_count=2)
    assert 0 < out[40, 40, 3] < 1
    np.testing.assert_allclose(out[..., 0], 100 * out[..., 3], atol=1e-5)
    np.testing.assert_array_equal(out[:, 44:], layer[:, 44:])


def test_compound_invalid_controls():
    for args in (dict(max_sigma=-0.001), dict(blur_map="other"), dict(blur_map={"shape": "unknown"})):
        with pytest.raises(ValueError):
            EffectStack(effects=[dict(kind="compound_blur", **args)])
    sigma = {"keys": [{"at": 0, "value": 0, "outgoing": {"value": 0.2}}, {"at": 1, "value": 0}]}
    stack = EffectStack(effects=[dict(kind="compound_blur", max_sigma=sigma)])
    with pytest.raises(ValueError, match="max_sigma"):
        stack.sample(0.5, width=32, height=32)


def test_box_fractional_coverage_and_alpha():
    layer = np.zeros((20, 32, 4), np.float32)
    layer[10, 16] = (1, 0.5, 0, 1)
    stack = EffectStack(effects=[dict(kind="box_blur", radius_x=0.075, radius_y=0)])
    out = render_stack(layer, stack, 0, frame_count=1)
    np.testing.assert_allclose(out[10, 14:19, 3], [0.125, 0.25, 0.25, 0.25, 0.125])
    np.testing.assert_array_equal(out[..., 0], out[..., 3])
    assert out[..., 3].sum() == pytest.approx(1)
    assert layer[10, 16, 3] == 1


def test_box_linked_axes_and_independent_curves():
    curve = {
        "keys": [
            {"at": 0, "value": 0, "outgoing": {"value": 0}},
            {"at": 1, "value": 0.1, "incoming": {"value": 0.1}},
        ]
    }
    op = dict(kind="box_blur", radius_x=curve, passes=2)
    stack = EffectStack(effects=[op, dict(op, radius_x=0, radius_y=curve)])
    assert stack == EffectStack.model_validate_json(stack.model_dump_json())
    square, vertical = stack.sample(0.25, width=40, height=64)
    assert square.radius_x_px == square.radius_y_px == vertical.radius_y_px == pytest.approx(0.625)
    assert vertical.radius_x_px == 0
    layer = np.ones((40, 64, 4), np.float32)
    np.testing.assert_array_equal(render_stack(layer, stack, 0, frame_count=4), layer)


def test_box_repeated_passes_spread_mask():
    mask = MaskEffect(shape="linear")
    op = dict(kind="box_blur", radius_x=0.1)
    once = run(mask, op)
    twice = run(mask, dict(op, passes=2))
    assert once[4, 8, 3] == 0 and twice[4, 8, 3] > 0
    np.testing.assert_allclose(twice[..., 0], 235 * twice[..., 3], atol=1e-4)


def test_box_invalid_controls():
    for opts in (
        dict(radius_x=-0.01),
        dict(radius_y=0.11),
        dict(passes=0),
        dict(passes=6),
        dict(passes=True),
    ):
        with pytest.raises(ValueError):
            EffectStack(effects=[dict(kind="box_blur", **opts)])
    curve = {"keys": [{"at": 0, "value": 0, "outgoing": {"value": 0.5}}, {"at": 1, "value": 0}]}
    stack = EffectStack(effects=[dict(kind="box_blur", radius_y=curve)])
    with pytest.raises(ValueError, match="Box radius"):
        stack.sample(0.5, width=32, height=32)


def test_displacement_png_order_and_subframes(tmp_path):
    from contextlib import closing

    import cv2

    from clipflow.rendering.displace import MapReader

    path = tmp_path / "field.png"
    path.write_bytes(cv2.imencode(".png", np.array([[[128, 0, 255, 255]]], np.uint8))[1].tobytes())
    op = dict(
        kind="displacement_map", asset_path=str(path), amount_x=0.25, amount_y=0.125, edge="transparent"
    )
    stack = EffectStack(effects=[op], motion_blur=MotionBlur(samples=3, shutter_degrees=180))
    assert stack == EffectStack.model_validate_json(stack.model_dump_json())
    layer = np.zeros((8, 12, 4), np.float32)
    layer[3, 4] = (1, 0.5, 0, 1)
    with closing(MapReader()) as maps:
        out = render_stack(layer, stack, 1, frame_count=2, maps=maps)
    np.testing.assert_array_equal(out[2, 6], layer[3, 4])
    assert out[..., 3].sum() == 1


def test_displacement_neutral_alpha_and_edges():
    from clipflow.rendering.displace import displace

    src = np.ones((4, 5, 4), np.float32)
    src[..., 0] = np.arange(5)

    def apply(code, alpha=255, **options):
        op = dict(kind="displacement_map", asset_path="a.png", amount_x=0.25, amount_y=0, **options)
        (sample,) = EffectStack(effects=[op]).sample(0, width=5, height=4)
        return displace(src, sample, np.array([[[code, 128, 128, alpha]]], np.uint8))

    np.testing.assert_array_equal(apply(128, channel_x="luma"), src)
    np.testing.assert_array_equal(apply(255, 0), src)
    np.testing.assert_array_equal(apply(255, channel_x="blue"), src)
    assert apply(255, edge="repeat")[0, 0, 0] == 4
    assert apply(255, edge="transparent")[0, 0, 3] == 0
    assert apply(255)[0, 0, 3] == 1
    assert apply(0)[0, 0, 0] == 1


def test_displacement_rejects_invalid_map_settings():
    for opts in (dict(start_frame=1), dict(amount_x=-1.1), dict(channel_y="bad")):
        with pytest.raises(ValueError):
            EffectStack(effects=[dict(kind="displacement_map", asset_path="map.png", **opts)])
    curve = {"keys": [{"at": 0, "value": 0, "outgoing": {"value": 4}}, {"at": 1, "value": 0}]}
    stack = EffectStack(effects=[dict(kind="displacement_map", asset_path="map.mov", amount_y=curve)])
    with pytest.raises(ValueError, match="displacement"):
        stack.sample(0.5, width=64, height=32)
