
import pytest

from clipflow.core.contracts.plan import EditPlan, TimelineClip
from clipflow.core.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap
from clipflow.picture.rendering.clip_renderer import timeline_video_parts


def clip(path="video.mp4", source=0, start=2, duration=1):
    return TimelineClip(asset_path=path, source_start=source, source_end=source + duration,
                        timeline_start=start, timeline_end=start + duration)


def test_submillisecond_overlap_cannot_duplicate_a_frame() -> None:
    plan = EditPlan(timeline_end=1, clips=[
        clip(start=0, duration=.5001),
        clip(start=.4999, duration=.5001),
    ])
    # Both trims round to frame 12 at 24 fps, but straddle the half-frame at 25 fps.
    parts, total = timeline_video_parts(plan, 24)
    assert sum(part.frame_count for part in parts) == total == 24
    with pytest.raises(ValueError, match="Overlapping"):
        timeline_video_parts(plan, 25)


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


def test_edit_plan_round_trips_defaults_and_rejects_retired_fields():
    from clipflow.core.contracts.plan import EditPlan

    clip = dict(asset_path="video.mp4", source_start=0, source_end=2, timeline_start=0, timeline_end=2)
    plan = EditPlan(timeline_end=2, clips=[clip])
    data = plan.model_dump(mode="json")
    assert data["clips"][0]["time_map"] is None
    assert EditPlan.model_validate(data) == plan
    with pytest.raises(ValueError, match="sfx_overlays"):
        EditPlan.model_validate(dict(data, sfx_overlays=[]))
