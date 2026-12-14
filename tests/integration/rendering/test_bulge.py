"""Check signed bulge geometry and stack integration."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import BulgeEffect, EffectStack
from clipflow.rendering.stack_cpu import render_stack


def warp(image, **opts):
    stack = EffectStack(effects=[BulgeEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("strength", [-0.95, -0.65, 0.65, 0.95])
def test_geometry(strength):
    y, x = np.mgrid[:121, :161]
    a = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    b = warp(a, strength=strength, radius=56 / 121)
    outside = np.hypot(x - 80, y - 60) >= 56
    np.testing.assert_array_equal(b[outside], a[outside])
    np.testing.assert_array_equal(b[60, 80], a[60, 80])
    assert np.diff(b[60, 80:, 0]).min() >= 0
    assert 108 - b[60, 108, 0] == pytest.approx(28 * strength * 0.75**2, abs=0.02)


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (24, 32)])
def test_identity_and_alpha(shape):
    a = np.random.default_rng(32).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    for kwargs in [dict(strength=0), dict(radius=0), dict(radius=1e-60)]:
        np.testing.assert_array_equal(warp(a, **kwargs), a)
    for edge in ("mirror", "transparent", "repeat"):
        b = warp(a, edge=edge, center_x=0.03, center_y=0.06, strength=-0.95, radius=2)
        assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


@pytest.mark.parametrize(
    "opts",
    [
        dict(radius=-1),
        dict(strength=0.96),
        dict(strength=-1),
        dict(center_y=1.01),
        dict(center_x=float("nan")),
        dict(edge="bad"),
    ],
)
def test_bad_controls(opts):
    with pytest.raises(ValueError):
        BulgeEffect(**opts)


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
