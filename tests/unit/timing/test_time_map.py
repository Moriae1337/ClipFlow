import math

import pytest

from clipflow.core.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap, source_at


@pytest.mark.parametrize("a,b", [(0.1, 100)])
def test_constant_speed_with_asymmetric_or_crossed_handles(a, b):
    left = TimeKeyframe(1, 10, outgoing=TimeHandle(0.5, a))
    right = TimeKeyframe(3, 11, incoming=TimeHandle(0.5, b))
    for i in range(61):
        assert source_at(left, right, 1 + i / 30) == pytest.approx(10 + i / 60, abs=1e-12)


@pytest.mark.parametrize("value", [math.nan])
def test_invalid_coordinates_and_handles(value):
    for args in [(value, 1), (1, value)]:
        with pytest.raises(ValueError):
            TimeKeyframe(*args)
        with pytest.raises(ValueError):
            TimeHandle(*args)


@pytest.mark.parametrize("speed,influence", [(0, 50), (1, 0.09), (1, 100.01)])
def test_handle_limits(speed, influence):
    with pytest.raises(ValueError):
        TimeHandle(speed, influence)


@pytest.mark.parametrize("keys", [(TimeKeyframe(0, 1),)])
def test_time_map_requires_a_segment(keys):
    with pytest.raises(ValueError, match="At least two"):
        TimeMap(keys)


def test_frame_sampling_follows_curve_through_internal_keys():
    impact = TimeKeyframe(0.5, 12.8, incoming=TimeHandle(2, 40), outgoing=TimeHandle(0.15, 70))
    curve = TimeMap((TimeKeyframe(0, 12), impact, TimeKeyframe(1.5, 13.1), TimeKeyframe(2, 14)))
    frames = curve.sample_frames(120)
    assert len(frames) == 120
    assert frames[0] == 12
    assert frames[30] == 12.8
    assert frames[90] == 13.1
    assert frames[-1] < 14
    assert all(a < b for a, b in zip(frames, frames[1:]))
    for i, source in enumerate(frames):
        assert curve.timeline_at(source) == pytest.approx(i / 60, abs=1e-9)
