
import pytest

from clipflow.core.contracts.plan import EditPlan, TimelineClip
from clipflow.core.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap
from clipflow.picture.rendering.commands import build_preview_command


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


def test_standalone_command_requires_frame_producer(tmp_path):
    first = mapped_clip(time_map=None, timeline_start=3, timeline_end=5)
    plan = EditPlan(music_path="music.mp3", music_start=3, music_end=7, clips=[first, mapped_clip()])
    output = tmp_path / "preview.mp4"
    with pytest.raises(ValueError, match="render_preview"):
        build_preview_command(plan, str(output), {})
    assert not output.exists()


def test_source_interval_covers_a_reversed_or_held_map():
    back = TimeMap((TimeKeyframe(0, 14), TimeKeyframe(1, 12), TimeKeyframe(2, 13)))
    assert mapped_clip(time_map=back).source_end == 14
    with pytest.raises(ValueError, match="lowest source"):
        mapped_clip(time_map=back, source_start=12.5)
    hold = TimeMap((TimeKeyframe(0, 13), TimeKeyframe(2, 13)))
    assert mapped_clip(time_map=hold).time_map == hold
    with pytest.raises(ValueError, match="lowest source"):
        mapped_clip(time_map=hold, source_start=13.5)
