"""Check angular blur on tiny premultiplied layers."""

import numpy as np
import pytest
from pydantic import ValidationError

from clipflow.contracts.effect_stack import EffectStack, SpinBlurEffect
from clipflow.rendering.spin import spin_blur
from clipflow.rendering.stack_cpu import render_stack


def test_spin_arc_and_stationary_pivot():
    layer = np.zeros((41, 61, 4), np.float32)
    layer[20, [30, 42]] = (1, 0.5, 0, 1)
    stack = EffectStack(effects=[{"kind": "spin_blur"}])
    out = render_stack(layer, stack, 0, frame_count=1)
    np.testing.assert_array_equal(out, spin_blur(layer, 8, 0.5, 0.5))
    assert out[20, 30, 3] == pytest.approx(1, abs=1e-6)
    assert 0 < out[19, 42, 3] == pytest.approx(out[21, 42, 3], abs=0.005)
    assert not out[:, 44:].any()
    np.testing.assert_array_equal(out[..., 0], out[..., 3])


def test_spin_curves_and_mask_order():
    def curve(a, b):
        return {
            "keys": [
                {"at": 0, "value": a, "outgoing": {"value": a}},
                {"at": 1, "value": b, "incoming": {"value": b}},
            ]
        }

    op = SpinBlurEffect(angle_deg=curve(0, 90), center_x=curve(0, 1), center_y=curve(1, 0))
    mask = {"kind": "mask", "shape": "linear"}
    stack = EffectStack(effects=[mask, op])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    layer = np.ones((32, 48, 4), np.float32)
    masked = render_stack(layer, EffectStack(effects=[mask]), 0, frame_count=1)
    for i in (0, 1, 3):
        t = i / 4
        v = t * t * (3 - 2 * t)
        out = render_stack(layer, stack, i, frame_count=4)
        np.testing.assert_allclose(out, spin_blur(masked, 90 * v, v, 1 - v), atol=1e-6)
    assert np.any((out[..., 3] > 0) & (out[..., 3] < 1))
    np.testing.assert_array_equal(out[..., 0], out[..., 3])


def test_spin_limits():
    for args in ({"angle_deg": -1}, {"angle_deg": 361}, {"center_x": 1.1}, {"center_y": float("nan")}):
        with pytest.raises(ValidationError):
            SpinBlurEffect(**args)
    op = SpinBlurEffect(
        angle_deg={"keys": [{"at": 0, "value": 0, "outgoing": {"value": 1200}}, {"at": 1, "value": 0}]}
    )
    with pytest.raises(ValueError, match="angle_deg"):
        op.sample(0.5, width=32, height=32)
    pixel = np.ones((1, 1, 4), np.float32)
    np.testing.assert_array_equal(spin_blur(pixel, 360, 0, 1), pixel)
