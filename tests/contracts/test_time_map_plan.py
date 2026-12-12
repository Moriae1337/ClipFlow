import json

import pytest
from pydantic import ValidationError

from clipflow.contracts.plan import EditPlan, TimelineClip
from clipflow.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap
from clipflow.rendering.renderer import build_preview_command


def mapped_clip(**overrides):
    impact = TimeKeyframe(1, 13.25, incoming=TimeHandle(2, 60), outgoing=TimeHandle(0.15, 80))
    fields = dict(
        asset_path="shot.mp4",
        source_start=12,
        source_end=14,
        timeline_start=5,
        timeline_end=7,
        time_map=TimeMap((TimeKeyframe(0, 12), impact, TimeKeyframe(2, 14))),
    )
    return TimelineClip(**{**fields, **overrides})


@pytest.mark.parametrize("speed", [None, 1.0, 0.5, 2.0])
def test_legacy_plan_omits_time_map(speed):
    fields = dict(asset_path="shot.mp4", source_start=12, source_end=14, timeline_start=5)
    fields["timeline_end"] = 5 + 2 / (speed or 1)
    if speed is not None:
        fields["speed"] = speed
    plan = EditPlan(music_path="music.mp3", music_start=5, music_end=9, clips=[fields])
    expected = dict(fields, speed=speed or 1.0)
    assert plan.clips[0].model_dump() == expected
    assert json.loads(plan.model_dump_json())["clips"] == [expected]
    assert EditPlan.model_validate_json(plan.model_dump_json()) == plan


def test_plan_round_trip_preserves_split_handles_and_sampling():
    clip = mapped_clip()
    plan = EditPlan(music_path="music.mp3", music_start=5, music_end=7, clips=[clip])
    restored = EditPlan.model_validate_json(plan.model_dump_json())
    assert restored == plan
    curve = restored.clips[0].time_map
    assert curve.speed_at(1, "incoming") == 2
    assert curve.speed_at(1) == 0.15
    assert curve.sample_frames(60) == clip.time_map.sample_frames(60)


def test_curve_can_change_duration_without_constant_speed():
    curve = TimeMap((TimeKeyframe(0, 12), TimeKeyframe(4, 14)))
    assert mapped_clip(timeline_end=9, time_map=curve).clip_duration == 4
    with pytest.raises(ValidationError, match="Source duration"):
        mapped_clip(timeline_end=9, time_map=None)


def test_conflicting_constant_speed_rejected():
    with pytest.raises(ValidationError, match="Cannot combine"):
        mapped_clip(speed=0.5)


@pytest.mark.parametrize(
    "at0,at1,src0,src1",
    [(0.002, 2, 12, 14), (0, 2.002, 12, 14), (0, 2, 11.998, 14), (0, 2, 12, 14.002)],
)
def test_curve_must_match_both_time_axes(at0, at1, src0, src1):
    curve = TimeMap((TimeKeyframe(at0, src0), TimeKeyframe(at1, src1)))
    with pytest.raises(ValidationError, match="match clip boundaries"):
        mapped_clip(time_map=curve)


def test_submillisecond_rounding_accepted():
    curve = TimeMap((TimeKeyframe(0.0005, 12.0005), TimeKeyframe(1.9995, 13.9995)))
    assert mapped_clip(time_map=curve).time_map == curve


def test_invalid_serialized_curve_rejected():
    fields = mapped_clip().model_dump(mode="json")
    fields["time_map"]["keyframes"][1]["source"] = 11
    with pytest.raises(ValidationError, match="must both increase"):
        TimelineClip.model_validate(fields)


def test_standalone_command_requires_frame_producer(tmp_path):
    first = mapped_clip(time_map=None, timeline_start=3, timeline_end=5)
    plan = EditPlan(music_path="music.mp3", music_start=3, music_end=7, clips=[first, mapped_clip()])
    output = tmp_path / "preview.mp4"
    with pytest.raises(ValueError, match="render_preview"):
        build_preview_command(plan, str(output), {})
    assert not output.exists()
