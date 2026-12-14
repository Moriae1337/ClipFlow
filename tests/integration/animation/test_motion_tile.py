"""Exercise tile orientation, animation, alpha and legacy transforms."""

import numpy as np
import pytest
from pydantic import ValidationError

from clipflow.contracts.effect_stack import EffectStack, MaskEffect, MotionTileEffect, TransformEffect
from clipflow.contracts.layer_effects import MotionBlur
from clipflow.contracts.transform import Transform2D
from clipflow.rendering.stack_cpu import render_stack


def source():
    image = np.ones((3, 4, 4), np.float32)
    image[:, :, 0] = [1, 2, 3, 4]
    return image


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("mirror", [2, 1, 1, 2]),
        ("repeat", [3, 4, 1, 2]),
        ("transparent", [0, 0, 1, 2]),
        ("legacy", [3, 2, 1, 2]),
    ],
)
def test_boundary(mode, expected):
    op = (
        TransformEffect(offset_x=0.5)
        if mode == "legacy"
        else MotionTileEffect(mode=mode, transform=Transform2D(offset_x=0.5))
    )
    stack = EffectStack(effects=[op])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    result = render_stack(source(), stack, 0, frame_count=1)
    np.testing.assert_array_equal(result[0, :, 0], expected)
    if mode == "transparent":
        assert not result[:, :2].any()
    else:
        assert np.all(result[:, :, 3] == 1)


@pytest.mark.parametrize("mode", ["mirror", "repeat"])
@pytest.mark.parametrize("size", [(1, 1), (7, 3), (4, 9)])
def test_rotation_and_multiple_tiles(mode, size):
    layer = np.ones((*size, 4), np.float32)
    op = MotionTileEffect(mode=mode, transform=Transform2D(scale=0.3, rotation_deg=33, offset_y=-2.75))
    np.testing.assert_allclose(render_stack(layer, EffectStack(effects=[op]), 0, frame_count=1), layer)


def test_mask_order_keeps_premultiplied_alpha():
    mask = MaskEffect(shape="linear")
    tile = MotionTileEffect(mode="repeat", transform=Transform2D(offset_x=0.5))
    a = render_stack(source(), EffectStack(effects=[mask, tile]), 0, frame_count=1)
    b = render_stack(source(), EffectStack(effects=[tile, mask]), 0, frame_count=1)
    assert not a[:, :2].any() and not b[:, 2:].any()
    assert a[0, 2, 3] == b[0, 0, 3] == 1


def test_shutter_animates_tile():
    stack = EffectStack(
        effects=[
            dict(
                kind="motion_tile",
                mode="repeat",
                transform={"offset_x": {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 1}]}},
            )
        ],
        motion_blur=MotionBlur(samples=2, shutter_degrees=360),
    )
    assert stack.sample(0, width=4, height=3, transform_progress=0.25)[0].transform.offset_x_px == 1
    assert render_stack(source(), stack, 0, frame_count=2)[0, 0, 0] == 2.5


@pytest.mark.parametrize("options", [{"mode": "loop"}, {"transform": {"scale": 0}}, {"offset_x": 0.1}])
def test_reject_bad_options(options):
    with pytest.raises(ValidationError):
        MotionTileEffect(**options)
