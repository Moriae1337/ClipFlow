"""Check turbulent motion on coordinate ramps."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import EffectStack, TurbulentDisplaceEffect
from clipflow.rendering.stack_cpu import render_stack


def warp(image, **opts):
    stack = EffectStack(effects=[TurbulentDisplaceEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("axis,fixed", [("x", 1), ("y", 0)])
def test_axis(axis, fixed):
    y, x = np.mgrid[:32, :48]
    image = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    result = warp(image, axis=axis, amount=-0.15)
    np.testing.assert_array_equal(result[..., fixed], image[..., fixed])
    assert not np.array_equal(result, image)


@pytest.mark.parametrize("shape", [(1, 1), (1, 12), (12, 1), (24, 36)])
def test_border(shape):
    image = np.random.default_rng(1).random((*shape, 4), dtype=np.float32)
    np.testing.assert_array_equal(warp(image, amount=0), image)
    pinned = warp(image, amount=0.2, pin_edges=0.25, edge="transparent")
    np.testing.assert_array_equal(pinned[[0, -1]], image[[0, -1]])
    np.testing.assert_array_equal(pinned[:, [0, -1]], image[:, [0, -1]])
    if min(shape) > 1:
        free = warp(image, amount=0.2, edge="transparent")
        np.testing.assert_array_equal(pinned[6:-6, 6:-6], free[6:-6, 6:-6])
        assert not np.array_equal(pinned[1], free[1])


@pytest.mark.parametrize(
    "opts",
    [dict(amount=1.01), dict(pin_edges=-0.1), dict(pin_edges=0.51), dict(axis="z"), dict(asset_path="a.png")],
)
def test_limits(opts):
    with pytest.raises(ValueError):
        TurbulentDisplaceEffect(**opts)
