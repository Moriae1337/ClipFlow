"""Verify one-sided mirrors and ordered stacking."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import EffectStack, MirrorEffect
from clipflow.rendering.stack_cpu import render_stack


def warp(a, *angles, **opts):
    stack = EffectStack(effects=[MirrorEffect(angle_deg=angle, **opts) for angle in angles])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(a, stack, 0, frame_count=1)


@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (7, 1), (7, 9), (12, 16)])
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
        np.testing.assert_array_equal(warp(a, angle), ref)
    np.testing.assert_array_equal(warp(a, 35, amount=0), a)


def test_angle_order():
    a = np.random.default_rng(40).random((25, 25, 4), dtype=np.float32)
    b = warp(a, -45, 0, 90)
    np.testing.assert_array_equal(b, b.transpose(1, 0, 2))
    np.testing.assert_array_equal(b, b[::-1, ::-1])
    assert not np.array_equal(b, warp(a, 0, 90, -45))


def test_edges_and_alpha():
    a = np.full((6, 10, 4), 0.25, np.float32)
    a[..., 3] = 0.5
    for edge in ("mirror", "repeat"):
        np.testing.assert_array_equal(warp(a, 0, center_x=0, edge=edge), a)
    np.testing.assert_array_equal(warp(a, 0, center_x=0, edge="transparent", amount=0.5), a * 0.5)
    np.testing.assert_array_equal(warp(a, 0, center_x=1, edge="transparent"), a)


@pytest.mark.parametrize(
    "opts",
    [
        dict(center_x=-0.01),
        dict(center_y=1.1),
        dict(angle_deg=float("inf")),
        dict(amount=1.1),
        dict(edge="bad"),
    ],
)
def test_invalid(opts):
    with pytest.raises(ValueError):
        MirrorEffect(**opts)


def test_curves():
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


def test_diagonal_line_remains_exact():
    y, x = np.mgrid[:181, :181]
    image = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    result = warp(image, -45)
    np.testing.assert_array_equal(result[x <= y], image[x <= y])
