"""Verify chromatic aberration across color channels."""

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
