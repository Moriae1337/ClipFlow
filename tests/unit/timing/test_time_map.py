import math

import pytest

from clipflow.core.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap, source_at


@pytest.mark.parametrize("a,b", [(0.1, 100), (100, 0.1), (80, 80)])
def test_constant_speed_with_asymmetric_or_crossed_handles(a, b):
    left = TimeKeyframe(1, 10, outgoing=TimeHandle(0.5, a))
    right = TimeKeyframe(3, 11, incoming=TimeHandle(0.5, b))
    for i in range(61):
        assert source_at(left, right, 1 + i / 30) == pytest.approx(10 + i / 60, abs=1e-12)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_invalid_coordinates_and_handles(value):
    for args in [(value, 1), (1, value)]:
        with pytest.raises(ValueError):
            TimeKeyframe(*args)
        with pytest.raises(ValueError):
            TimeHandle(*args)


@pytest.mark.parametrize("speed,influence", [(-1, 50), (1, 0.09), (1, 100.01)])
def test_handle_limits(speed, influence):
    with pytest.raises(ValueError):
        TimeHandle(speed, influence)


@pytest.mark.parametrize("keys", [(TimeKeyframe(0, 1),), ()])
def test_time_map_requires_a_segment(keys):
    with pytest.raises(ValueError, match="At least two"):
        TimeMap(keys)


def test_frame_lookup_includes_both_endpoints_and_rejects_outside_times():
    curve = TimeMap((TimeKeyframe(1, 12), TimeKeyframe(2, 10), TimeKeyframe(3, 10)))
    assert [curve.source_at(t) for t in (1, 1.5, 2, 3)] == [12, 11, 10, 10]
    for invalid in (True, math.nan, 0.99, 3.01):
        with pytest.raises(ValueError, match="inside the segment"):
            curve.source_at(invalid)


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


def test_curve_eases_to_a_stop_holds_and_returns():
    stop = TimeHandle(0, 60)
    curve = TimeMap((TimeKeyframe(0, 12), TimeKeyframe(1, 13, incoming=stop),
                     TimeKeyframe(1.5, 13, outgoing=stop), TimeKeyframe(2.5, 12.5)))
    frames = curve.sample_frames(150)
    assert curve.source_range == (12, 13) and not curve.forward
    assert all(a < b for a, b in zip(frames[:60], frames[1:61]))
    assert set(frames[60:91]) == {13}
    assert all(a > b for a, b in zip(frames[90:], frames[91:]))
    assert frames[60] - frames[59] < 1e-3  # The stop is gradual.
    assert curve.timeline_at(12.75) < 1  # The first pass answers for a repeated source time.
    assert curve.timeline_at(13) == 1


@pytest.mark.parametrize("keys", [
    (TimeKeyframe(1, 2), TimeKeyframe(1, 3)),
    (TimeKeyframe(0, 2, outgoing=TimeHandle(1)), TimeKeyframe(1, 2)),
    (TimeKeyframe(0, 2, outgoing=TimeHandle(4, 100)), TimeKeyframe(1, 3)),
    (TimeKeyframe(1, 10, outgoing=TimeHandle(0.5, 100)), TimeKeyframe(3, 11, incoming=TimeHandle(0.5, 100))),
])
def test_unusable_segments_are_rejected(keys):
    with pytest.raises(ValueError):
        TimeMap(keys)
