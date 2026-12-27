"""Check directional, spin and zoom blur in an effect stack."""

import numpy as np
import pytest
from pydantic import ValidationError

from clipflow.core.contracts.effects.blur import DirectionalBlurEffect, SpinBlurEffect, ZoomBlurEffect
from clipflow.picture.rendering.raster.blurs import spin_blur


@pytest.mark.parametrize("effect,param,high", [
    (DirectionalBlurEffect, "angle_deg", 8000),
    (ZoomBlurEffect, "amount", 2),
])
def test_excursion(effect, param, high):
    curve = {"keys": [
        {"at": 0, "value": 0, "outgoing": {"value": high}},
        {"at": 1, "value": 0, "incoming": {"value": high}},
    ]}
    with pytest.raises(ValueError, match=param):
        effect(**{param: curve}).sample(0.5, width=32, height=32)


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
