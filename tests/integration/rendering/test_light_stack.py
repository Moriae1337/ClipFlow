"""Verify shared light operations on normalized and limited-range layers."""

import numpy as np
import pytest

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.picture.rendering.raster.stack_cpu import render_stack


def test_radial_channels_and_curve_bounds():
    x = np.linspace(0, 1, 65, dtype=np.float32)
    a = np.ones((3, 65, 4), np.float32)
    a[..., :3] = x[None, :, None]
    op = dict(kind="chromatic_aberration", amount=0.1)
    stack = EffectStack(effects=[op])
    out = render_stack(a, stack, 0, frame_count=1)
    np.testing.assert_array_equal(out[..., 1], a[..., 1])
    np.testing.assert_array_equal(out[1, [12, 32, 52], 0], x[[14, 32, 50]])
    np.testing.assert_array_equal(out[1, [12, 32, 52], 2], x[[10, 32, 54]])
    op["amount"] = dict(keys=[dict(at=0, value=0, outgoing=dict(value=1)), dict(at=1, value=0)])
    animated = EffectStack(effects=[op])
    assert render_stack(a, animated, 0, frame_count=2) is a
    with pytest.raises(ValueError, match="amount"):
        render_stack(a, animated, 1, frame_count=2)


def test_light_ray_direction_and_bypass():
    a = np.zeros((9, 65, 4), np.float32)
    a[..., 3] = 1
    a[4, 32, :3] = 1

    def draw(**options):
        stack = EffectStack(effects=[dict(kind="light_rays", **options)])
        return render_stack(a, stack, 0, frame_count=1)

    left = draw(center_x=0, tint="#FF0000")
    right = draw(center_x=1, tint="#FF0000")
    assert left[4, 38, 0] > 0 and left[4, 26, 0] == 0
    np.testing.assert_allclose(left, right[:, ::-1], atol=1e-6)
    np.testing.assert_array_equal(left[..., 1:], a[..., 1:])
    assert draw(intensity=0) is a and draw(length=0) is a
    a[4, 32] = 0
    assert draw(center_x=0) is a
    with pytest.raises(ValueError, match="threshold"):
        draw(threshold=1)


def test_sweep_projection_and_bypass():
    a = np.zeros((5, 9, 4), np.float32)
    a[..., 3] = 0.5
    a[0, 0, 0] = 1.2

    def draw(**options):
        stack = EffectStack(effects=[dict(kind="light_sweep", intensity=1, tint="#FF0000", **options)])
        return render_stack(a, stack, 0, frame_count=1)

    expected = a.copy()
    expected[:, 4, 0] = 0.5
    np.testing.assert_array_equal(draw(width=0.2), expected)
    expected = a.copy()
    expected[1:4, :, 0] = 0.5
    np.testing.assert_array_equal(draw(width=0.8, softness=0, angle_deg=90), expected)
    expected[[1, 3], :, 0] = 0.25
    np.testing.assert_array_equal(draw(width=0.8, angle_deg=90), expected)
    assert draw(width=0) is a and draw(position=-1) is a
    with pytest.raises(ValueError, match="position"):
        draw(position=2.1)


def test_flare_geometry_and_bypass():
    a = np.zeros((21, 41, 4), np.float32)
    a[..., 3] = 1
    op = dict(kind="lens_flare", center_x=0.5 - 10 / 41, core=0, halo=0, streak=0, radius=0.2)

    def draw(**kwargs):
        stack = EffectStack(effects=[{**op, **kwargs}])
        return render_stack(a, stack, 0, frame_count=1)

    reflected = draw()
    assert reflected[10, 30, 0] > 0 and reflected[10, 10, 0] == 0
    assert draw(ghost_distance=0)[10, 20, 0] > 0
    assert draw(ghost=0) is a and draw(radius=0) is a
    line = draw(ghost=0, streak=1, tint="#00FFFF")
    assert line[10, 20, 1] > 0 and line[10, 20, 0] == line[15, 10, 1] == 0
    with pytest.raises(ValueError, match="intensity"):
        draw(intensity=9)


def test_leak_direction_seed_and_bypass():
    a = np.zeros((21, 32, 4), np.float32)
    a[..., 3] = 1

    def draw(**options):
        stack = EffectStack(effects=[dict(kind="light_leaks", **options)])
        return render_stack(a, stack, 0, frame_count=1)

    left = draw(texture=0)
    assert left[0, 0, 0] > 0
    np.testing.assert_array_equal(left[:, 16:], a[:, 16:])
    np.testing.assert_allclose(left, draw(texture=0, angle_deg=180)[:, ::-1], atol=1e-6)
    first = draw(seed=7)
    assert not np.array_equal(first, draw(seed=8))
    np.testing.assert_array_equal(first, draw(seed=7))
    assert draw(reach=0) is a and draw(intensity=0) is a
    with pytest.raises(ValueError, match="texture"):
        draw(texture=1.1)
