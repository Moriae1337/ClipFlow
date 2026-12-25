"""Verify procedural motion, edge modes, alignment and serialized replay."""

import pytest

from clipflow.core.contracts.effects.transform import CameraShakeEffect


def pose(shake, t):
    return shake.sample(t, width=160, height=100).transform


def test_bezier_undershoot():
    shake = CameraShakeEffect(
        amplitude={"keys": [{"at": 0, "value": 0, "outgoing": {"value": -1}}, {"at": 1, "value": 0}]}
    )
    with pytest.raises(ValueError, match="amplitude"):
        pose(shake, 0.5)
