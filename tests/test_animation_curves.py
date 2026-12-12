from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from clipflow.animation.curves import linearize
from clipflow.contracts.scalar_curve import ScalarCurve, ScalarHandle, ScalarKey


def pulse():
    h = ScalarHandle(value=0)
    return ScalarCurve(keys=(
        ScalarKey(at=0, value=0, outgoing=h),
        ScalarKey(at=.5, value=1, incoming=h, outgoing=h),
        ScalarKey(at=1, value=0, incoming=h),
    ))


@pytest.mark.parametrize("frame", [0, 15, 29])
def test_frame_hold(frame):
    values = {0: 0, frame: 1, frame + 1: 0, 30: 0}
    for hold in (False, True):
        c = ScalarCurve(keys=tuple(ScalarKey(at=i / 30, value=v, hold=hold and i < 30)
                                   for i, v in values.items()))
        c = ScalarCurve.model_validate_json(c.model_dump_json())
        active = [i for i in range(30) if c.value_at(i / 30)]
        assert active == ([frame] if hold or frame == 0 else list(range(1, frame + 1)))
        if hold:
            with pytest.raises(ValueError, match="discrete"):
                linearize(c, 30, Fraction(30))


def test_invalid_hold():
    for left, right in [({}, {"hold": True}), ({"hold": True}, {"incoming": {"value": 0}}),
                        ({"hold": True, "outgoing": {"value": 0}}, {}), ({"hold": 1}, {})]:
        with pytest.raises(ValueError):
            ScalarCurve(keys=(ScalarKey(at=0, value=0, **left), ScalarKey(at=1, value=1, **right)))


def test_linearized_pulse():
    c = pulse()
    metrics = []
    for n, rate in product((6, 12, 30, 60), ("24", "30", "60", "24000/1001", "30000/1001")):
        fps = Fraction(rate)
        base = linearize(c, n, fps, budget=3)
        result = linearize(c, n, fps, budget=32)
        assert base.issue == "key_budget"
        assert not result.issue
        assert result.max_error <= .01 < base.max_error
        ticks, values = zip(*result.points)
        t = np.arange(n) / n
        expected = (1 - abs(2 * t - 1)) ** 3
        err = abs(np.interp(t * float(n * 1000 / fps), ticks, values) - expected)
        assert max(err) == pytest.approx(result.max_error)
        metrics.append((n, rate, len(ticks), base.max_error, result.max_error))
    print(metrics)


def test_unrepresentable_ticks():
    with pytest.raises(ValueError, match="same target tick"):
        linearize(pulse(), 1, Fraction(1000))
    assert linearize(pulse(), 6, Fraction(60), tolerance=0).issue == "time_resolution"
