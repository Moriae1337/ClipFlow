"""Check effects that move pixels: warps, lenses, waves and mirrors."""

import numpy as np
import pytest

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.effects.warps import (
    BezierWarpEffect,
    BulgeEffect,
    CornerPinEffect,
    MeshWarpEffect,
    MirrorEffect,
    OpticsEffect,
    PolarCoordinatesEffect,
    RippleEffect,
    TwirlEffect,
    WaveWarpEffect,
)
from clipflow.picture.rendering.raster.stack_cpu import render_stack


def warp_bezier(image, **opts):
    stack = EffectStack(effects=[BezierWarpEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("shape", [(7, 1)])
def test_identity_and_alpha(shape):
    a = np.random.default_rng(36).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    np.testing.assert_array_equal(warp_bezier(a), a)
    b = warp_bezier(a, left=[dict(x=0.1, y=0)] * 2, top=[dict(x=0, y=0.1)] * 2)
    assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


def warp(a, points, **opts):
    stack = EffectStack(effects=[MeshWarpEffect(points=points, **opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(a, stack, 0, frame_count=1)


@pytest.mark.parametrize("shape", [(48, 80)])
def test_rectangular_grid(shape):
    a = np.random.default_rng(38).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    b = warp(
        a,
        [dict(row=1, column=2, dx=-0.1, dy=0.1), dict(row=1, column=3, dx=0.05, dy=-0.08)],
        rows=3,
        columns=6,
    )
    assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


def test_intermediate_fold():
    curve = dict(
        keys=[dict(at=0, value=0, outgoing=dict(value=0.4)), dict(at=1, value=0, incoming=dict(value=0.4))]
    )
    op = MeshWarpEffect(points=[dict(row=2, column=2, dx=curve)])
    with pytest.raises(ValueError, match="Folded"):
        op.sample(0.5, width=60, height=40)


def warp_smooth_mesh(image, points, **opts):
    stack = EffectStack(effects=[MeshWarpEffect(points=points, **opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


def test_local_slope():
    y, x = np.mgrid[:181, :321]
    image = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    pts = [dict(row=2, column=2, dx=32 / 321, dy=-12 / 181)]
    a = warp_smooth_mesh(image, pts)
    np.testing.assert_array_equal(a, warp_smooth_mesh(image, pts, interpolation="bilinear"))
    b = warp_smooth_mesh(image, pts, interpolation="smooth")
    np.testing.assert_allclose(b[78, 192], image[90, 160], atol=0.03)
    outside = (abs(x - 160) > 321 / 4) | (abs(y - 90) > 181 / 4)
    np.testing.assert_array_equal(b[outside], image[outside])

    def jump(frame):
        return np.linalg.norm(np.diff(frame[78, 191:194, :2], n=2, axis=0))

    assert jump(b) < 0.5 * jump(a)


@pytest.mark.parametrize("shape", [(1, 1)])
def test_non_square(shape):
    a = np.random.default_rng(39).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    np.testing.assert_array_equal(warp_smooth_mesh(a, [], interpolation="smooth"), a)
    b = warp_smooth_mesh(a, [dict(row=1, column=2, dx=-0.07, dy=0.09)], rows=3, columns=6, interpolation="smooth")
    assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


def test_fold_between_nodes():
    pts = [dict(row=2, column=2, dx=0.18)]
    assert MeshWarpEffect(points=pts).interpolation == "bilinear"
    with pytest.raises(ValueError, match="Unsafe smooth"):
        MeshWarpEffect(points=pts, interpolation="smooth")


def warp_corner_pin(image, **opts):
    stack = EffectStack(effects=[CornerPinEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("shape", [(32, 48)])
def test_identity_and_translation(shape):
    image = np.random.default_rng(35).random((*shape, 4), dtype=np.float32)
    image[..., :3] *= image[..., 3:]
    np.testing.assert_array_equal(warp_corner_pin(image), image)
    dx = 1 / shape[1]
    out = warp_corner_pin(
        image,
        top_left=dict(x=dx, y=0),
        top_right=dict(x=1 + dx, y=0),
        bottom_left=dict(x=dx, y=1),
        bottom_right=dict(x=1 + dx, y=1),
    )
    np.testing.assert_allclose(out[:, 1:], image[:, :-1], atol=1e-6)
    np.testing.assert_allclose(out[:, 0], 0, atol=1e-6)


def test_fold_during_curve():
    x = dict(keys=[dict(at=0, value=0, outgoing=dict(value=2)), dict(at=1, value=0, incoming=dict(value=2))])
    op = CornerPinEffect(top_left=dict(x=x, y=0))
    with pytest.raises(ValueError, match="convex"):
        op.sample(0.5, width=80, height=40)


def warp_bulge(image, **opts):
    stack = EffectStack(effects=[BulgeEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("shape", [(1, 7)])
def test_identity_and_alpha_bulge(shape):
    a = np.random.default_rng(32).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    for kwargs in [dict(strength=0), dict(radius=0), dict(radius=1e-60)]:
        np.testing.assert_array_equal(warp_bulge(a, **kwargs), a)
    for edge in ("mirror", "transparent", "repeat"):
        b = warp_bulge(a, edge=edge, center_x=0.03, center_y=0.06, strength=-0.95, radius=2)
        assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


def test_animated():
    curve = dict(keys=[dict(at=0, value=0.25), dict(at=1, value=0.75)])
    s = BulgeEffect(radius=curve, center_x=curve, center_y=curve, strength=curve).sample(
        0.5, width=80, height=40
    )
    assert (s.x_px, s.y_px, s.radius_px, s.strength) == pytest.approx((39.5, 19.5, 20, 0.5))
    bad = BulgeEffect(
        strength=dict(
            keys=[
                dict(at=0, value=0.5, outgoing=dict(value=2)),
                dict(at=1, value=0.5, incoming=dict(value=2)),
            ]
        )
    )
    with pytest.raises(ValueError, match="strength"):
        bad.sample(0.5, width=80, height=40)


def warp_twirl(image, **opts):
    stack = EffectStack(effects=[TwirlEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("size", [(1, 9)])
def test_identity_and_edges(size):
    a = np.ones((*size, 4), np.float32)
    for kw in [dict(radius=0), dict(angle_deg=0), dict(radius=1e-60)]:
        np.testing.assert_array_equal(warp_twirl(a, **kw), a)
    for edge in ("repeat", "mirror", "transparent"):
        r = warp_twirl(a, center_x=0, center_y=0, edge=edge, angle_deg=180, radius=2)
        if edge == "transparent":
            assert r[0, 0, 3] < 1
        else:
            np.testing.assert_allclose(r, 1)


def test_animated_controls():
    curve = dict(keys=[dict(at=0, value=0.25), dict(at=1, value=0.75)])
    op = TwirlEffect(radius=curve, center_x=curve, center_y=curve, falloff=curve, angle_deg=curve)
    s = op.sample(0.5, width=80, height=40)
    assert (s.x_px, s.y_px, s.radius_px, s.angle_deg, s.falloff) == pytest.approx((39.5, 19.5, 20, 0.5, 0.5))
    bad = TwirlEffect(
        radius=dict(
            keys=[
                dict(at=0, value=0.1, outgoing=dict(value=-1)),
                dict(at=1, value=0.1, incoming=dict(value=-1)),
            ]
        )
    )
    with pytest.raises(ValueError, match="radius"):
        bad.sample(0.5, width=80, height=40)


def warp_ripple(image, **opts):
    stack = EffectStack(effects=[RippleEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("shape", [(1, 1)])
def test_edges(shape):
    a = np.random.default_rng(33).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    for kwargs in [dict(radius=0), dict(amplitude=0), dict(radius=1e-60)]:
        np.testing.assert_array_equal(warp_ripple(a, **kwargs), a)
    for edge in ("mirror", "repeat", "transparent"):
        b = warp_ripple(a, center_x=0.03, center_y=0.05, edge=edge, amplitude=-0.1, radius=2)
        assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


def test_curves():
    curve = dict(keys=[dict(at=0, value=0.25), dict(at=1, value=0.75)])
    op = RippleEffect(
        **dict.fromkeys(("center_x", "center_y", "amplitude", "radius", "phase", "wavelength"), curve)
    )
    s = op.sample(0.5, width=80, height=40)
    assert (s.x_px, s.y_px, s.radius_px, s.amplitude_px, s.phase, s.wavelength_px) == pytest.approx(
        (39.5, 19.5, 20, 20, 0.5, 20)
    )
    bad = RippleEffect(
        wavelength=dict(
            keys=[
                dict(at=0, value=0.1, outgoing=dict(value=-1)),
                dict(at=1, value=0.1, incoming=dict(value=-1)),
            ]
        )
    )
    with pytest.raises(ValueError, match="wavelength"):
        bad.sample(0.5, width=80, height=40)


def warp_wave(image, **kwargs):
    op = WaveWarpEffect(**kwargs)
    stack = EffectStack(effects=[op])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize(
    "shape,values",
    [
        ("triangle", [0, 1, 0, -1]),
    ],
)
def test_quarters(shape, values):
    y, x = np.mgrid[:32, :48]
    image = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    params = dict(shape=shape, wavelength=0.5, amplitude=0.125)
    a = warp_wave(image, **params)
    np.testing.assert_array_equal(16 - a[16, :16:4, 1], 4 * np.array(values))
    np.testing.assert_array_equal(a, warp_wave(image, phase=1, **params))
    np.testing.assert_array_equal(a, warp_wave(image, direction_deg=360, **params))
    b = warp_wave(image, direction_deg=90, **params)
    np.testing.assert_array_equal(b[:16:4, 16, 0] - 16, 4 * np.array(values))
    np.testing.assert_array_equal(b[..., 1], image[..., 1])
    np.testing.assert_array_equal(warp_wave(image, phase=0.25, **params)[16, 4:20, 1], a[16, :16, 1])


@pytest.mark.parametrize(
    "opts",
    [
        dict(amplitude=1.01),
    ],
)
def test_limits(opts):
    with pytest.raises(ValueError):
        WaveWarpEffect(**opts)


def test_curves_wave():
    curve = dict(
        keys=[dict(at=0, value=0.1, outgoing=dict(value=-1)), dict(at=1, value=0.1, incoming=dict(value=-1))]
    )
    op = WaveWarpEffect(wavelength=curve)
    with pytest.raises(ValueError, match="wavelength"):
        op.sample(0.5, width=64, height=32)
    other = WaveWarpEffect(amplitude=curve, phase=curve, direction_deg=curve)
    sample = other.sample(0.5, width=64, height=32)
    assert sample.y_px < 0 and 0 < sample.wave.phase < 1


def warp_optics(image, **opts):
    stack = EffectStack(effects=[OpticsEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("fov", [60])
def test_projection(fov):
    y, x = np.mgrid[:91, :161]
    a = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    b = warp_optics(a, fov_deg=fov, edge="transparent")
    c = warp_optics(a, fov_deg=fov, mode="reverse", edge="transparent")
    np.testing.assert_array_equal(b[45, 80], a[45, 80])
    np.testing.assert_array_equal(c[45, 80], a[45, 80])
    np.testing.assert_allclose(b[..., 3], 1)
    assert b[45, 100, 0] < 100 < c[45, 100, 0]
    assert warp_optics(a, fov_deg=fov, compensation=0, edge="transparent")[0, 0, 3] < 1


@pytest.mark.parametrize("shape", [(1, 1)])
def test_identity_edges(shape):
    a = np.random.default_rng(34).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    for mode in ("fisheye", "reverse"):
        np.testing.assert_array_equal(warp_optics(a, mode=mode, fov_deg=0), a)
        for edge in ("mirror", "repeat", "transparent"):
            b = warp_optics(a, mode=mode, fov_deg=160, center_x=0, center_y=0.65, edge=edge)
            assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


def test_animated_optics():
    curve = dict(keys=[dict(at=0, value=0.25), dict(at=1, value=0.75)])
    s = OpticsEffect(center_x=curve, center_y=curve, compensation=curve, fov_deg=curve).sample(
        0.5, width=80, height=40
    )
    assert (s.x_px, s.y_px, s.compensation, s.fov_deg) == pytest.approx((39.5, 19.5, 0.5, 0.5))
    bad = OpticsEffect(
        fov_deg=dict(
            keys=[
                dict(at=0, value=80, outgoing=dict(value=240)),
                dict(at=1, value=80, incoming=dict(value=240)),
            ]
        )
    )
    with pytest.raises(ValueError, match="fov_deg"):
        bad.sample(0.5, width=80, height=40)


def warp_mirror(a, *angles, **opts):
    stack = EffectStack(effects=[MirrorEffect(angle_deg=angle, **opts) for angle in angles])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(a, stack, 0, frame_count=1)


@pytest.mark.parametrize("shape", [(1, 8)])
def test_cardinal(shape):
    a = np.random.default_rng(40).random((*shape, 4), dtype=np.float32)
    h, w = shape
    y, x = np.indices(shape)
    for angle, ref in [
        (0, a[y, np.minimum(x, w - 1 - x)]),
        (180, a[y, np.maximum(x, w - 1 - x)]),
        (90, a[np.minimum(y, h - 1 - y), x]),
        (-90, a[np.maximum(y, h - 1 - y), x]),
    ]:
        np.testing.assert_array_equal(warp_mirror(a, angle), ref)
    np.testing.assert_array_equal(warp_mirror(a, 35, amount=0), a)


def test_curves_mirror():
    curve = dict(keys=[dict(at=0, value=0.25), dict(at=1, value=0.75)])
    op = MirrorEffect(center_x=curve, center_y=curve, angle_deg=curve, amount=curve)
    s = op.sample(0.5, width=80, height=40)
    assert (s.x_px, s.y_px, s.angle_deg, s.amount) == pytest.approx((39.5, 19.5, 0.5, 0.5))
    op = MirrorEffect(
        amount=dict(
            keys=[dict(at=0, value=0, outgoing=dict(value=2)), dict(at=1, value=0, incoming=dict(value=2))]
        )
    )
    with pytest.raises(ValueError, match="amount"):
        op.sample(0.5, width=80, height=40)


def warp_polar(image, **opts):
    stack = EffectStack(effects=[PolarCoordinatesEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("shape, mode", [
    ((1, 1), "unwrap"),
])
def test_edges_polar(mode, shape):
    a = np.random.default_rng(37).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    np.testing.assert_array_equal(warp_polar(a, mode=mode, amount=0), a)
    np.testing.assert_array_equal(warp_polar(a, mode=mode, rotation_deg=-30), warp_polar(a, mode=mode, rotation_deg=330))
    for edge in ("mirror", "repeat", "transparent"):
        b = warp_polar(a, mode=mode, center_x=0, center_y=0.1, edge=edge, radius=0.005, amount=0.6)
        assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


def test_animated_polar():
    curve = dict(keys=[dict(at=0, value=0.25), dict(at=1, value=0.75)])
    s = PolarCoordinatesEffect(
        center_x=curve, center_y=curve, amount=curve, radius=curve, rotation_deg=curve
    ).sample(0.5, width=80, height=40)
    assert (s.x_px, s.y_px, s.amount, s.radius_px, s.rotation) == pytest.approx(
        (39.5, 19.5, 0.5, 20, 0.5 / 360)
    )
    op = PolarCoordinatesEffect(
        radius=dict(
            keys=[
                dict(at=0, value=0.1, outgoing=dict(value=-1)),
                dict(at=1, value=0.1, incoming=dict(value=-1)),
            ]
        )
    )
    with pytest.raises(ValueError, match="radius"):
        op.sample(0.5, width=80, height=40)
