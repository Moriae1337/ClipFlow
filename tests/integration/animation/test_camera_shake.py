"""Check camera shake amplitude validation during sampling."""

import pytest

from clipflow.core.contracts.effects.transform import CameraShakeEffect


def test_bezier_undershoot():
    shake = CameraShakeEffect(
        amplitude={"keys": [{"at": 0, "value": 0, "outgoing": {"value": -1}}, {"at": 1, "value": 0}]}
    )
    with pytest.raises(ValueError, match="amplitude"):
        shake.sample(0.5, width=160, height=100)
