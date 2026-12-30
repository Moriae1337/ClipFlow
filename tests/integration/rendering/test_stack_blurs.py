"""Check directional and zoom blur in an effect stack."""

import pytest

from clipflow.core.contracts.effects.blur import DirectionalBlurEffect, ZoomBlurEffect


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
