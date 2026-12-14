"""Check animated line blur in the layer stack."""

import numpy as np
import pytest
from pydantic import ValidationError

from clipflow.contracts.effect_stack import DirectionalBlurEffect, EffectStack
from clipflow.rendering.directional import directional_blur
from clipflow.rendering.stack_cpu import render_stack


def curve(a, b):
    return {
        "keys": [
            {"at": 0, "value": a, "outgoing": {"value": a}},
            {"at": 1, "value": b, "incoming": {"value": b}},
        ]
    }


@pytest.mark.parametrize("height,width", [(1, 1), (40, 60), (60, 40)])
def test_default_and_curves(height, width):
    layer = np.random.default_rng(18).random((height, width, 4), dtype=np.float32)
    layer[..., :3] *= layer[..., 3:]
    stack = EffectStack(effects=[{"kind": "directional_blur"}])
    np.testing.assert_array_equal(
        render_stack(layer, stack, 0, frame_count=1), directional_blur(layer, 0.04, 0)
    )
    op = DirectionalBlurEffect(length=curve(0, 0.5), angle_deg=curve(-90, 90))
    stack = EffectStack(effects=[op])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    for i in range(4):
        t = i / 4
        v = t * t * (3 - 2 * t)
        out = render_stack(layer, stack, i, frame_count=4)
        np.testing.assert_allclose(out, directional_blur(layer, 0.5 * v, 180 * v - 90), atol=1e-6)


@pytest.mark.parametrize(
    "param,value",
    [
        ("length", -0.01),
        ("length", 0.51),
        ("length", curve(0, 0.51)),
        ("angle_deg", 3601),
        ("angle_deg", curve(-3601, 0)),
        ("length", float("nan")),
    ],
)
def test_invalid_keys(param, value):
    with pytest.raises(ValidationError):
        DirectionalBlurEffect(**{param: value})


@pytest.mark.parametrize("param,high", [("length", 1), ("angle_deg", 8000)])
def test_excursion(param, high):
    c = curve(0, 0)
    c["keys"][0]["outgoing"]["value"] = high
    c["keys"][1]["incoming"]["value"] = high
    with pytest.raises(ValueError, match=param):
        DirectionalBlurEffect(**{param: c}).sample(0.5, width=32, height=32)


def test_mask_order_with_shake():
    layer = np.ones((64, 64, 4), dtype=np.float32)
    mask = {"kind": "mask", "shape": "linear"}
    line = DirectionalBlurEffect(length=0.25)
    shake = {"kind": "camera_shake", "amplitude": 0.03}
    a = render_stack(layer, EffectStack(effects=[shake, mask, line]), 0, frame_count=1)
    b = render_stack(layer, EffectStack(effects=[shake, line, mask]), 0, frame_count=1)
    assert 0 < a[32, 32, 3] < 1 and b[32, 32, 3] == 0
    np.testing.assert_array_equal(a[..., 0], a[..., 3])
