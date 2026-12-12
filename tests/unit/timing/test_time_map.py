import math

import pytest

from clipflow.contracts.time_map import (
    FrameSelection,
    TimeHandle,
    TimeKeyframe,
    TimeMap,
    select_frame,
    source_at,
)


def test_linear_time_map():
    left = TimeKeyframe(at=0.0, source=10.0)
    right = TimeKeyframe(at=2.0, source=11.0)

    assert source_at(left, right, 1.0) == pytest.approx(10.5)


def test_impact_has_independent_incoming_and_outgoing_speeds():
    start = TimeKeyframe(0, 12, outgoing=TimeHandle(1.5))
    impact = TimeKeyframe(1, 13.25, incoming=TimeHandle(2, 60), outgoing=TimeHandle(0.15, 80))
    end = TimeKeyframe(2, 14, incoming=TimeHandle(1))

    assert source_at(start, impact, 0.5) == pytest.approx(12.450871, abs=1e-6)
    assert source_at(impact, end, 1.5) == pytest.approx(13.398574, abs=1e-6)
    assert source_at(start, impact, 1) == source_at(impact, end, 1) == impact.source
    dt = 1e-6
    assert (impact.source - source_at(start, impact, 1 - dt)) / dt == pytest.approx(2, abs=1e-5)
    assert (source_at(impact, end, 1 + dt) - impact.source) / dt == pytest.approx(0.15, abs=1e-5)


@pytest.mark.parametrize("a,b", [(0.1, 100), (100, 0.1), (90, 90)])
def test_constant_speed_with_asymmetric_or_crossed_handles(a, b):
    left = TimeKeyframe(1, 10, outgoing=TimeHandle(0.5, a))
    right = TimeKeyframe(3, 11, incoming=TimeHandle(0.5, b))
    for i in range(61):
        assert source_at(left, right, 1 + i / 30) == pytest.approx(10 + i / 60, abs=1e-12)


def test_missing_handle_follows_average_speed():
    left = TimeKeyframe(2, 10, outgoing=TimeHandle(0.5))
    right = TimeKeyframe(3, 11)
    assert source_at(left, right, 2) == 10
    assert source_at(left, right, 3) == 11
    assert source_at(left, right, 2.5) == pytest.approx(10.4375)


@pytest.mark.parametrize("speed,influence", [(5, 100 / 3), (3, 100 / 3), (0.5, 100), (1e200, 50)])
def test_reject_stop_or_reverse_even_when_sampling_an_endpoint(speed, influence):
    handle = TimeHandle(speed, influence)
    left = TimeKeyframe(0, 0, outgoing=handle)
    right = TimeKeyframe(1, 1, incoming=handle)
    with pytest.raises(ValueError):
        source_at(left, right, 0)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1, True])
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


@pytest.mark.parametrize("at,source", [(1, 2), (0, 2), (2, 1), (2, 0)])
def test_reject_nonincreasing_keyframes(at, source):
    with pytest.raises(ValueError):
        source_at(TimeKeyframe(1, 1), TimeKeyframe(at, source), 1)


@pytest.mark.parametrize("at", [0.99, 2.01, math.nan, math.inf, True])
def test_reject_invalid_sample_time(at):
    with pytest.raises(ValueError):
        source_at(TimeKeyframe(1, 1), TimeKeyframe(2, 2), at)


@pytest.mark.parametrize("count", [2, 3, 17, 100])
def test_time_map_selects_each_segment_and_preserves_keys(count):
    keys = tuple(TimeKeyframe(i + 1, 10 + i**2) for i in range(count))
    curve = TimeMap(keys)
    for key in keys:
        assert curve.source_at(key.at) == key.source
    for left, right in zip(keys, keys[1:]):
        assert curve.source_at(left.at + 0.5) == (left.source + right.source) / 2


def test_time_map_uses_independent_handles_and_stays_forward():
    impact = TimeKeyframe(0.5, 12.8, incoming=TimeHandle(2, 40), outgoing=TimeHandle(0.15, 70))
    curve = TimeMap((TimeKeyframe(0, 12), impact, TimeKeyframe(1.5, 13.1), TimeKeyframe(2, 14)))
    dt = 1e-6
    assert curve.source_at(impact.at) == impact.source
    assert (impact.source - curve.source_at(impact.at - dt)) / dt == pytest.approx(2, abs=1e-5)
    assert (curve.source_at(impact.at + dt) - impact.source) / dt == pytest.approx(0.15, abs=1e-5)
    assert curve.source_at(1.75) == pytest.approx(13.55)
    samples = [curve.source_at(i / 60) for i in range(121)]
    assert all(a < b for a, b in zip(samples, samples[1:]))


@pytest.mark.parametrize("keys", [(), (TimeKeyframe(0, 1),)])
def test_time_map_requires_a_segment(keys):
    with pytest.raises(ValueError, match="At least two"):
        TimeMap(keys)


@pytest.mark.parametrize("last", [TimeKeyframe(1, 3), TimeKeyframe(2, 1), TimeKeyframe(2, 2.1)])
def test_time_map_validates_later_segments_at_construction(last):
    with pytest.raises(ValueError):
        TimeMap((TimeKeyframe(0, 1), TimeKeyframe(1, 2, outgoing=TimeHandle(5)), last))


@pytest.mark.parametrize("at", [0.99, 3.01, math.nan, math.inf, -math.inf, True])
def test_time_map_rejects_invalid_sample_times(at):
    curve = TimeMap((TimeKeyframe(1, 10), TimeKeyframe(2, 12), TimeKeyframe(3, 13)))
    with pytest.raises(ValueError):
        curve.source_at(at)


def test_smoothing_matches_speeds_across_joins_without_moving_keys():
    keys = (TimeKeyframe(0, 12), TimeKeyframe(0.5, 12.8), TimeKeyframe(1.5, 13.1), TimeKeyframe(2, 14))
    original = TimeMap(keys)
    curve = original.smoothed()

    assert original.keyframes == keys
    assert all(k.incoming is None and k.outgoing is None for k in original.keyframes)
    assert curve.keyframes[0] == keys[0]
    assert curve.keyframes[-1] == keys[-1]
    assert all(curve.source_at(k.at) == k.source for k in keys)
    assert curve.smoothed() == curve

    dt = 1e-6
    for key, expected in zip(curve.keyframes[1:-1], (48 / 95, 18 / 35)):
        assert key.incoming == key.outgoing
        assert key.incoming.speed == pytest.approx(expected)
        assert (key.source - curve.source_at(key.at - dt)) / dt == pytest.approx(expected, abs=1e-5)
        assert (curve.source_at(key.at + dt) - key.source) / dt == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize(
    "incoming,outgoing",
    [(TimeHandle(2, 40), None), (None, TimeHandle(0.15, 70)), (TimeHandle(2, 40), TimeHandle(0.15, 70))],
)
def test_smoothing_preserves_whole_manual_key_and_smooths_its_neighbor(incoming, outgoing):
    impact = TimeKeyframe(0.5, 12.8, incoming=incoming, outgoing=outgoing)
    curve = TimeMap((TimeKeyframe(0, 12), impact, TimeKeyframe(1.5, 13.1), TimeKeyframe(2, 14)))
    result = curve.smoothed()
    assert result.keyframes[1] == impact
    assert result.keyframes[2].incoming is not None
    assert result.smoothed() == result


def test_smoothing_rejects_conflict_with_manual_handle():
    start = TimeKeyframe(0, 0, outgoing=TimeHandle(3.9))
    curve = TimeMap((start, TimeKeyframe(1, 1), TimeKeyframe(2, 5)))
    with pytest.raises(ValueError, match="stop or reverse"):
        curve.smoothed()
    assert curve.source_at(1) == 1


def test_smoothing_single_segment_is_unchanged():
    curve = TimeMap((TimeKeyframe(0, 0), TimeKeyframe(2, 1)))
    assert curve.smoothed() == curve


def test_linear_inverse_and_speed_use_clip_local_seconds():
    curve = TimeMap((TimeKeyframe(2, 10), TimeKeyframe(4, 11), TimeKeyframe(5, 13)))
    assert curve.timeline_at(10.25) == 2.5
    assert curve.timeline_at(12) == 4.5
    assert curve.speed_at(3) == 0.5
    assert curve.speed_at(4, side="incoming") == 0.5
    assert curve.speed_at(4) == 2
    assert curve.speed_at(4.5, side="incoming") == 2


def test_speed_at_split_and_boundary_keys():
    curve = TimeMap(
        (
            TimeKeyframe(0, 12, outgoing=TimeHandle(1.5)),
            TimeKeyframe(1, 13.25, incoming=TimeHandle(2, 60), outgoing=TimeHandle(0.15, 80)),
            TimeKeyframe(2, 14, incoming=TimeHandle(1)),
        )
    )
    assert curve.speed_at(0, side="incoming") == 1.5
    assert curve.speed_at(1, side="incoming") == 2
    assert curve.speed_at(1, side="outgoing") == curve.speed_at(1) == 0.15
    assert curve.speed_at(2) == 1
    assert curve.timeline_at(13.25) == 1


@pytest.mark.parametrize("mode", ["linear", "smooth", "manual"])
def test_inverse_round_trip_and_speed_on_frame_grid(mode):
    key = TimeKeyframe(0.5, 12.8)
    if mode == "manual":
        key = TimeKeyframe(0.5, 12.8, incoming=TimeHandle(2, 40), outgoing=TimeHandle(0.15, 70))
    curve = TimeMap((TimeKeyframe(0, 12), key, TimeKeyframe(1.5, 13.1), TimeKeyframe(2, 14)))
    if mode == "smooth":
        curve = curve.smoothed()
    for key in curve.keyframes:
        assert curve.timeline_at(key.source) == key.at
    for i in range(121):
        t = i / 60
        assert curve.timeline_at(curve.source_at(t)) == pytest.approx(t, abs=1e-9)
        source = 12 + t
        assert curve.source_at(curve.timeline_at(source)) == pytest.approx(source, abs=1e-9)
        if i not in (0, 30, 90, 120):
            dt = 1e-6
            slope = (curve.source_at(t + dt) - curve.source_at(t - dt)) / (2 * dt)
            assert curve.speed_at(t) == pytest.approx(slope, abs=1e-5)


@pytest.mark.parametrize("value", [0.99, 3.01, math.nan, math.inf, -math.inf, True, None, "2"])
def test_speed_and_inverse_reject_invalid_queries(value):
    curve = TimeMap((TimeKeyframe(1, 1), TimeKeyframe(3, 3)))
    with pytest.raises(ValueError):
        curve.speed_at(value)
    with pytest.raises(ValueError):
        curve.timeline_at(value)


def test_speed_rejects_unknown_side():
    curve = TimeMap((TimeKeyframe(1, 1), TimeKeyframe(3, 3)))
    with pytest.raises(ValueError, match="side"):
        curve.speed_at(2, side="both")


def test_frame_sampling_half_speed():
    curve = TimeMap((TimeKeyframe(0.0, 10.0), TimeKeyframe(2.0, 11.0)))
    frames = curve.sample_frames(60)
    assert len(frames) == 60
    assert frames[0] == 10.0
    assert frames[30] == pytest.approx(10.5)
    assert frames[-1] == pytest.approx(10 + 59 / 60)


@pytest.mark.parametrize("fps", [24, 25, 30, 50, 60, 120])
@pytest.mark.parametrize("speed", [0.15, 0.25, 0.5, 1, 2])
def test_frame_sampling_linear_grid_with_nonzero_start(fps, speed):
    curve = TimeMap((TimeKeyframe(3, 10), TimeKeyframe(5, 10 + 2 * speed)))
    frames = curve.sample_frames(frame_count=2 * fps)
    assert frames == pytest.approx(tuple(10 + i * speed / fps for i in range(2 * fps)), abs=1e-12)
    assert frames[-1] < curve.keyframes[-1].source


@pytest.mark.parametrize("smooth", [False, True])
def test_frame_sampling_follows_curve_through_internal_keys(smooth):
    impact = TimeKeyframe(0.5, 12.8)
    if not smooth:
        impact = TimeKeyframe(0.5, 12.8, incoming=TimeHandle(2, 40), outgoing=TimeHandle(0.15, 70))
    curve = TimeMap((TimeKeyframe(0, 12), impact, TimeKeyframe(1.5, 13.1), TimeKeyframe(2, 14)))
    if smooth:
        curve = curve.smoothed()
    frames = curve.sample_frames(120)
    assert len(frames) == 120
    assert frames[0] == 12
    assert frames[30] == 12.8
    assert frames[90] == 13.1
    assert frames[-1] < 14
    assert all(a < b for a, b in zip(frames, frames[1:]))
    for i, source in enumerate(frames):
        assert curve.timeline_at(source) == pytest.approx(i / 60, abs=1e-9)


def test_frame_sampling_uses_budget_even_when_duration_is_fractional():
    curve = TimeMap((TimeKeyframe(2, 10), TimeKeyframe(2.37, 11)))
    assert curve.sample_frames(1) == (10,)
    assert curve.sample_frames(7) == pytest.approx(tuple(10 + i / 7 for i in range(7)), abs=1e-12)


@pytest.mark.parametrize("count", [0, -1, 1.5, 60.0, True, False, None, "60"])
def test_frame_sampling_rejects_invalid_budget(count):
    curve = TimeMap((TimeKeyframe(0, 10), TimeKeyframe(2, 11)))
    with pytest.raises(ValueError, match="positive integer"):
        curve.sample_frames(count)


@pytest.mark.parametrize("target,index", [(0, 0), (10, 0), (10.04, 1), (10.12, 2), (11, 2)])
def test_frame_selection_reuses_exact_or_boundary_frame(target, index):
    assert select_frame([10, 10.04, 10.12], target) == FrameSelection(index, index, 0.0)


@pytest.mark.parametrize("target", [-1, 0, 1])
def test_frame_selection_single_frame(target):
    assert select_frame((0,), target) == FrameSelection(0, 0, 0.0)


def test_frame_selection_uses_local_gap_on_irregular_grid():
    stamps = (12.0, 12.04, 12.12, 12.15)
    selected = select_frame(stamps, 12.06)
    assert (selected.left, selected.right) == (1, 2)
    assert selected.alpha == pytest.approx(0.25)


def test_frame_selection_from_half_speed_samples():
    curve = TimeMap((TimeKeyframe(0, 10), TimeKeyframe(1, 10.5)))
    stamps = (10.0, 10.25, 10.5)
    assert [select_frame(stamps, t) for t in curve.sample_frames(4)] == [
        FrameSelection(0, 0, 0.0),
        FrameSelection(0, 1, 0.5),
        FrameSelection(1, 1, 0.0),
        FrameSelection(1, 2, 0.5),
    ]


@pytest.mark.parametrize(
    "stamps", [(), (0, 1, 1), (0, 2, 1), (math.nan,), (0, math.inf), (-math.inf, 1), (True,), (0, None)]
)
def test_frame_selection_validates_entire_sequence_before_matching(stamps):
    with pytest.raises(ValueError):
        select_frame(stamps, 0)


@pytest.mark.parametrize("target", [math.nan, math.inf, -math.inf, True, None, "0"])
def test_frame_selection_rejects_invalid_target(target):
    with pytest.raises(ValueError):
        select_frame((0, 1), target)
