"""Check curved layer edges and the inverse solver."""

import numpy as np
import pytest

from clipflow.contracts.bezier_warp import BezierWarpEffect
from clipflow.contracts.effect_stack import EffectStack
from clipflow.rendering.stack_cpu import render_stack


def warp(image, **opts):
    stack = EffectStack(effects=[BezierWarpEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (7, 1), (260, 120)])
def test_identity_and_alpha(shape):
    a = np.random.default_rng(36).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    np.testing.assert_array_equal(warp(a), a)
    b = warp(a, left=[dict(x=0.1, y=0)] * 2, top=[dict(x=0, y=0.1)] * 2)
    assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


@pytest.mark.parametrize("edge", ["top", "bottom", "left", "right"])
def test_edge(edge):
    a = np.ones((100, 100, 4), np.float32)
    p = dict(top=(0, 0.2), bottom=(0, -0.2), left=(0.2, 0), right=(-0.2, 0))[edge]
    b = warp(a, **{edge: [dict(x=p[0], y=p[1])] * 2})
    assert b[..., 3].min() == 0 and b[50, 50, 3] == 1
    assert np.count_nonzero(b[..., 3] < 0.5) > 800


def test_handle_order():
    a = np.ones((144, 128, 4), np.float32)
    p = [dict(x=0, y=0.18), dict(x=0, y=0)]
    left = warp(a, top=p)
    right = warp(a, top=p[::-1])
    np.testing.assert_allclose(left, right[:, ::-1], atol=1e-5)
    assert left[:, 32, 3].sum() < left[:, 96, 3].sum()


@pytest.mark.parametrize("value", [0.35, -0.4, float("nan")])
def test_unsafe(value):
    with pytest.raises(ValueError):
        BezierWarpEffect(top=[dict(x=0, y=value)] * 2)


def test_overshoot():
    curve = dict(
        keys=[dict(at=0, value=0, outgoing=dict(value=0.6)), dict(at=1, value=0, incoming=dict(value=0.6))]
    )
    op = BezierWarpEffect(top=[dict(x=0, y=curve)] * 2)
    with pytest.raises(ValueError, match="slope"):
        op.sample(0.5, width=32, height=32)
