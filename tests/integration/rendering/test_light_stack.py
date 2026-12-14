"""Verify shared light operations on normalized and limited-range layers."""

import numpy as np
import pytest

from clipflow.animation.model import Animation, Effect
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.light_effects import LightEffect
from clipflow.rendering.animation import apply_animation
from clipflow.rendering.blend import _encode, _rgb
from clipflow.rendering.stack_cpu import render_stack

KINDS = ("glow", "bloom", "flash", "vignette", "halation", "rgb_split")


def image():
    a = np.random.default_rng(41).random((32, 48, 4), dtype=np.float32)
    a[:5, :5, :3] = [1, 0, 0]
    a[..., 3] = 1
    return a


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("space", ["rgb", "bt601", "bt709"])
def test_shared_render(kind, space):
    a = image()
    item = dict(kind=kind, mix=0.73)
    if kind in ("bloom", "flash", "halation", "glow"):
        item["tint"] = "#E5AA88"
    stack = EffectStack(effects=[item])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    plan = Animation(video="a.mp4", frames=2, effects=[Effect(id="probe", **item)])
    expected = apply_animation(a[..., :3], plan, 1)
    a[..., :3] = _encode(a[..., :3], space)
    original = a.copy()
    result = render_stack(
        a, stack, 1, frame_count=2, yuv=space != "rgb", matrix=space if space != "rgb" else "bt601"
    )
    np.testing.assert_array_equal(a, original)
    np.testing.assert_array_equal(result[..., 3], 1)
    np.testing.assert_allclose(
        result[..., :3], _encode(expected, space), atol=1e-6 if space == "rgb" else 0.002
    )


@pytest.mark.parametrize("kind", KINDS)
def test_alpha_and_bypass(kind):
    a = image()
    a[:8] = 0
    a[8:16] *= 0.5
    a[16:20] *= 0.001
    s = EffectStack(effects=[dict(kind=kind, mix=0)])
    assert render_stack(a, s, 0, frame_count=1) is a
    out = render_stack(a, EffectStack(effects=[dict(kind=kind)]), 0, frame_count=1)
    np.testing.assert_array_equal(out[..., 3], a[..., 3])
    np.testing.assert_array_equal(out[:8], 0)
    assert np.isfinite(out).all() and np.all(out[..., :3] <= out[..., 3:] + 1e-6)


@pytest.mark.parametrize(
    "op",
    [
        dict(kind="glow", params=dict(threshold=0.5)),
        dict(kind="vignette", tint="#ffffff"),
        dict(kind="flash", tint="bad"),
        dict(kind="halation", params=dict(radius=0)),
        dict(kind="rgb_split", params=dict(offset_x=0.26)),
        dict(kind="flash", mix=1.1),
        dict(kind="bloom", params=dict(intensity=float("nan"))),
    ],
)
def test_invalid(op):
    with pytest.raises(ValueError):
        EffectStack(effects=[op])


@pytest.mark.parametrize("param", ["mix", "intensity"])
def test_overshoot(param):
    curve = dict(
        keys=[dict(at=0, value=0, outgoing=dict(value=2)), dict(at=1, value=0, incoming=dict(value=2))]
    )
    opts = dict(mix=curve) if param == "mix" else dict(params=dict(intensity=curve))
    op = LightEffect(kind="bloom", **opts)
    with pytest.raises(ValueError, match=param):
        op.sample(0.5, width=64, height=48)


def test_order_and_coverage():
    a = image()
    for kind in KINDS:
        for h, w in [(1, 1), (1, 7), (7, 1)]:
            out = render_stack(a[:h, :w], EffectStack(effects=[dict(kind=kind)]), 0, frame_count=1)
            assert out.shape == (h, w, 4) and np.isfinite(out).all()
    flash = dict(kind="flash", tint="#FFFFFF")
    fade = dict(kind="opacity", value=0.5)
    edge = dict(kind="vignette")

    def apply(ops):
        return render_stack(a, EffectStack(effects=ops), 0, frame_count=1)

    np.testing.assert_allclose(apply([fade, flash]), 0.5)
    assert not np.array_equal(apply([flash, edge]), apply([edge, flash]))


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


@pytest.mark.parametrize("space", ["bt601", "bt709"])
@pytest.mark.parametrize(
    "effect",
    [
        dict(kind="chromatic_aberration", center_y=0.8, amount=-0.2),
        dict(kind="light_rays"),
        dict(kind="light_sweep"),
        dict(kind="lens_flare"),
        dict(kind="light_leaks"),
    ],
)
def test_optical_alpha_and_matrix(space, effect):
    a = image()
    a[:8] = 0
    a[8:16] *= 0.5
    stack = EffectStack(effects=[effect])
    reference = render_stack(a, stack, 0, frame_count=1)
    np.testing.assert_array_equal(reference[..., 3], a[..., 3])
    np.testing.assert_array_equal(reference[:8], 0)

    yuv = a.copy()
    yuv[..., :3] = _encode(_rgb(a, "rgb"), space) * a[..., 3:]
    out = render_stack(yuv, stack, 0, frame_count=1, yuv=True, matrix=space)
    np.testing.assert_allclose(out[..., :3], _encode(_rgb(reference, "rgb"), space) * a[..., 3:], atol=0.002)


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
