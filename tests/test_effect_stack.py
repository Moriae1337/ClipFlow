"""Exercise ordered, tagged, renderer-independent operations."""

import pytest
from pydantic import ValidationError

from clipflow.contracts.effect_stack import (
    BlurEffect,
    EffectStack,
    MaskEffect,
    OpacityEffect,
    TransformEffect,
)
from clipflow.contracts.scalar_curve import ScalarCurve, ScalarKey


def test_order_and_repetition_round_trip():
    curve = ScalarCurve(keys=(ScalarKey(at=0, value=0), ScalarKey(at=1, value=1)))
    stack = EffectStack(
        effects=(
            OpacityEffect(value=0),
            MaskEffect(shape="ellipse"),
            BlurEffect(sigma=curve),
            TransformEffect(offset_x=curve),
            OpacityEffect(value=curve),
        )
    )
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    samples = stack.sample(0.5, width=80, height=100, transform_progress=0.25)
    assert samples[0] == 0
    assert samples[1].coverage(40, 50) == 1
    assert samples[2].sigma_px == 40
    assert samples[3].offset_x_px == 20
    assert samples[4] == 0.5


def test_empty_chain_still_validates():
    assert EffectStack().sample(1, width=1, height=1) == ()
    for invalid in ({"progress": False}, {"width": 0}, {"transform_progress": float("nan")}):
        with pytest.raises(ValueError):
            EffectStack().sample(**{"progress": 0, "height": 1, "width": 1, **invalid})


@pytest.mark.parametrize(
    "op",
    [
        {},
        {"kind": "bad"},
        {"kind": "opacity", "sigma": 1},
        {"kind": "mask"},
        {"kind": "transform", "scale": 0},
    ],
)
def test_invalid_operation(op):
    with pytest.raises(ValidationError):
        EffectStack(effects=[op])
