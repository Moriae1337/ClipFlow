import pytest

from clipflow.application.editing.time_map_preview import TimeMapPoint, preview_time_map
from clipflow.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap


def test_preview_includes_both_boundaries_with_nonzero_start():
    curve = TimeMap((TimeKeyframe(3, 10), TimeKeyframe(5, 11)))
    points = preview_time_map(curve)
    assert len(points) == 121
    assert points[0] == TimeMapPoint(3, 10, 0.5, 0.5)
    assert points[60] == TimeMapPoint(4, 10.5, 0.5, 0.5)
    assert points[-1] == TimeMapPoint(5, 11, 0.5, 0.5)


@pytest.mark.parametrize("at", [1.0, 1.003])
@pytest.mark.parametrize("samples", [1, 4, 30, 120])
def test_preview_retains_both_sides_of_a_split_key_exactly_once(at, samples):
    impact = TimeKeyframe(at, 13.25, incoming=TimeHandle(2, 60), outgoing=TimeHandle(0.15, 80))
    curve = TimeMap((TimeKeyframe(0, 12), impact, TimeKeyframe(2, 14)))
    points = preview_time_map(curve, samples)
    grid = {2 * i / samples for i in range(samples + 1)}
    assert [p.at for p in points] == sorted(grid | {at})
    assert [p for p in points if p.at == at] == [TimeMapPoint(at, 13.25, 2, 0.15)]
    assert points[0].source == 12
    assert points[-1].source == 14


def test_preview_matches_smoothed_curve_between_keys():
    curve = TimeMap((TimeKeyframe(0, 12), TimeKeyframe(1, 13.25), TimeKeyframe(2, 14))).smoothed()
    points = preview_time_map(curve, 4)
    assert points[1].source == pytest.approx(curve.source_at(0.5))
    assert points[1].incoming_speed == points[1].outgoing_speed == curve.speed_at(0.5)
    assert points[2] == TimeMapPoint(1, 13.25, 0.9375, 0.9375)


@pytest.mark.parametrize("samples", [0, -1, 1.5, True, False, None, "120"])
def test_preview_requires_positive_integer_samples(samples):
    curve = TimeMap((TimeKeyframe(0, 12), TimeKeyframe(1, 13)))
    with pytest.raises(ValueError, match="Sample count must be a positive integer"):
        preview_time_map(curve, samples)
