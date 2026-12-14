"""Exercise corner pin projection and sampled validity."""

import numpy as np
import pytest

from clipflow.contracts.corner_pin import CornerPinEffect
from clipflow.contracts.effect_stack import EffectStack
from clipflow.rendering.stack_cpu import render_stack


def warp(image, **opts):
    stack = EffectStack(effects=[CornerPinEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (8, 1), (32, 48)])
def test_identity_and_translation(shape):
    image = np.random.default_rng(35).random((*shape, 4), dtype=np.float32)
    image[..., :3] *= image[..., 3:]
    np.testing.assert_array_equal(warp(image), image)
    dx = 1 / shape[1]
    out = warp(
        image,
        top_left=dict(x=dx, y=0),
        top_right=dict(x=1 + dx, y=0),
        bottom_left=dict(x=dx, y=1),
        bottom_right=dict(x=1 + dx, y=1),
    )
    np.testing.assert_allclose(out[:, 1:], image[:, :-1], atol=1e-6)
    np.testing.assert_allclose(out[:, 0], 0, atol=1e-6)


@pytest.mark.parametrize("x,y", [(1, 0), (0.8, 0.8), (1, 1), (-5, 0), (float("nan"), 0), (0.9999999, 0)])
def test_invalid(x, y):
    with pytest.raises(ValueError):
        CornerPinEffect(top_left=dict(x=x, y=y))


def test_fold_during_curve():
    x = dict(keys=[dict(at=0, value=0, outgoing=dict(value=2)), dict(at=1, value=0, incoming=dict(value=2))])
    op = CornerPinEffect(top_left=dict(x=x, y=0))
    with pytest.raises(ValueError, match="convex"):
        op.sample(0.5, width=80, height=40)


def test_premultiplied_edge_and_horizon():
    a = np.full((100, 100, 4), 0.5, np.float32)
    b = warp(a, top_left=dict(x=0.4, y=0.4), top_right=dict(x=0.6, y=0.4))
    assert np.all(b[:39] == 0)
    assert np.all(b[70, 50] == 0.5)
    assert np.any((b[..., 3] > 0) & (b[..., 3] < 0.5))
    np.testing.assert_array_equal(b[..., 0], b[..., 3])


def test_animated():
    curve = dict(keys=[dict(at=0, value=0), dict(at=1, value=0.25)])
    op = CornerPinEffect(top_left=dict(x=curve, y=curve))
    assert op.sample(0.5, width=80, height=40).corners[0] == pytest.approx((9.5, 4.5))
