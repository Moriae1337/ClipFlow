"""Verify animated radial blur and ordered layer composition."""

import numpy as np
import pytest
from pydantic import ValidationError

from clipflow.contracts.effect_stack import EffectStack, ZoomBlurEffect
from clipflow.rendering.stack_cpu import render_stack
from clipflow.rendering.zoom import zoom_blur


def curve(a, b):
    return {
        "keys": [
            {"at": 0, "value": a, "outgoing": {"value": a}},
            {"at": 1, "value": b, "incoming": {"value": b}},
        ]
    }


@pytest.mark.parametrize("height,width", [(1, 1), (40, 60), (60, 40)])
def test_zoom_curves(height, width):
    layer = np.random.default_rng(19).random((height, width, 4), dtype=np.float32)
    layer[..., :3] *= layer[..., 3:]
    stack = EffectStack(effects=[{"kind": "zoom_blur"}])
    np.testing.assert_array_equal(
        render_stack(layer, stack, 0, frame_count=1), zoom_blur(layer, 0.08, 0.5, 0.5)
    )
    op = ZoomBlurEffect(amount=curve(0, 0.75), center_x=curve(0, 1), center_y=curve(1, 0))
    stack = EffectStack(effects=[op])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    for i in range(4):
        t = i / 4
        v = t * t * (3 - 2 * t)
        out = render_stack(layer, stack, i, frame_count=4)
        np.testing.assert_allclose(out, zoom_blur(layer, 0.75 * v, v, 1 - v), atol=1e-6)


@pytest.mark.parametrize(
    "param,value",
    [
        ("amount", -0.01),
        ("amount", 0.751),
        ("amount", curve(0, 0.8)),
        ("center_x", 1.1),
        ("center_y", curve(-0.01, 0)),
        ("amount", float("nan")),
        ("center_y", True),
    ],
)
def test_zoom_invalid_keys(param, value):
    with pytest.raises(ValidationError):
        ZoomBlurEffect(**{param: value})


@pytest.mark.parametrize("param", ["amount", "center_x", "center_y"])
def test_zoom_excursion(param):
    c = curve(0, 0)
    c["keys"][0]["outgoing"]["value"] = 2
    c["keys"][1]["incoming"]["value"] = 2
    with pytest.raises(ValueError, match=param):
        ZoomBlurEffect(**{param: c}).sample(0.5, width=32, height=32)


def test_zoom_mask_order_and_alpha():
    layer = np.ones((64, 64, 4), dtype=np.float32)
    mask = {"kind": "mask", "shape": "linear"}
    zoom = ZoomBlurEffect(amount=0.5, center_x=0.25)
    a = render_stack(layer, EffectStack(effects=[mask, zoom]), 0, frame_count=1)
    b = render_stack(layer, EffectStack(effects=[zoom, mask]), 0, frame_count=1)
    assert 0 < a[32, 32, 3] < 1 and b[32, 32, 3] == 0
    np.testing.assert_array_equal(a[..., 0], a[..., 3])


def test_zoom_with_shake_and_directional():
    layer = np.random.default_rng(19).random((48, 64, 4), dtype=np.float32)
    layer[..., :3] *= layer[..., 3:]
    base = EffectStack(effects=[{"kind": "camera_shake"}, {"kind": "directional_blur", "angle_deg": 35}])
    stack = EffectStack(effects=[*base.effects, ZoomBlurEffect(amount=0.2, center_y=0.28)])
    first = render_stack(layer, base, 0, frame_count=12)
    out = render_stack(layer, stack, 0, frame_count=12)
    np.testing.assert_array_equal(out, zoom_blur(first, 0.2, 0.5, 0.28))
    assert not np.array_equal(out, first)
