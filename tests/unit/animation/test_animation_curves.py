"""Check animation curves and their scalar form."""

import pytest

from clipflow.core.contracts.scalar_curve import ScalarCurve, ScalarKey


@pytest.mark.parametrize("frame", [0, 12])
def test_frame_hold(frame):
    values = {0: 0, frame: 1, frame + 1: 0, 30: 0}
    for hold in (False, True):
        c = ScalarCurve(keys=tuple(ScalarKey(at=i / 30, value=v, hold=hold and i < 30)
                                   for i, v in values.items()))
        c = ScalarCurve.model_validate_json(c.model_dump_json())
        active = [i for i in range(30) if c.value_at(i / 30)]
        assert active == ([frame] if hold or frame == 0 else list(range(1, frame + 1)))


def test_invalid_hold():
    for left, right in [({}, {"hold": True}), ({"hold": True}, {"incoming": {"value": 0}}),
                        ({"hold": True, "outgoing": {"value": 0}}, {}), ({"hold": 1}, {})]:
        with pytest.raises(ValueError):
            ScalarCurve(keys=(ScalarKey(at=0, value=0, **left), ScalarKey(at=1, value=1, **right)))
