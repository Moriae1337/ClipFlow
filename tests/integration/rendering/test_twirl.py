"""Exercise the twirl stack operation on premultiplied layers."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import EffectStack, TwirlEffect
from clipflow.rendering.stack_cpu import render_stack


def warp(image, **opts):
    stack = EffectStack(effects=[TwirlEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("sign", [-1, 1])
def test_signed_rotation(sign):
    image = np.zeros((41, 41, 4), np.float32)
    image[20, 30] = [0.4, 0.2, 0.1, 0.5]
    out = warp(image, angle_deg=sign * 180, radius=20 / 41, falloff=1)
    np.testing.assert_array_equal(out[20 + sign * 10, 20], image[20, 30])
    assert out[20, 30, 3] == 0
    assert np.all(out[..., :3] <= out[..., 3:])


@pytest.mark.parametrize("size", [(1, 1), (1, 9), (32, 48)])
def test_identity_and_edges(size):
    a = np.ones((*size, 4), np.float32)
    for kw in [dict(radius=0), dict(angle_deg=0), dict(radius=1e-60)]:
        np.testing.assert_array_equal(warp(a, **kw), a)
    for edge in ("repeat", "mirror", "transparent"):
        r = warp(a, center_x=0, center_y=0, edge=edge, angle_deg=180, radius=2)
        if edge == "transparent":
            assert r[0, 0, 3] < 1
        else:
            np.testing.assert_allclose(r, 1)


@pytest.mark.parametrize(
    "opts",
    [
        dict(angle_deg=3601),
        dict(center_x=-0.01),
        dict(center_y=1.1),
        dict(radius=-0.1),
        dict(falloff=0),
        dict(edge="bad"),
    ],
)
def test_invalid(opts):
    with pytest.raises(ValueError):
        TwirlEffect(**opts)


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
