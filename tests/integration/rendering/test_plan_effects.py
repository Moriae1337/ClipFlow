"""Check transition timing, recipe ordering and preview safety."""

import pytest
from pydantic import ValidationError

from clipflow.core.contracts.plan import EditPlan, TimelineClip
from clipflow.editing.project.preview import render_preview
from clipflow.picture.rendering.commands import build_preview_command


def clip(start, end):
    return TimelineClip(
        asset_path="shot.mp4",
        source_start=1,
        source_end=1 + (end - start),
        timeline_start=start,
        timeline_end=end,
    )


def plan(*steps, fps=30, clips=None):
    return EditPlan(
        music_path="song.wav",
        music_start=5,
        music_end=7,
        clips=clips if clips is not None else [clip(5, 6), clip(6, 7)],
        transition_fps=fps,
        transitions=steps,
    )


def step(**options):
    return {"after_clip": 0, "duration_frames": 6, **options}


@pytest.mark.parametrize("fps", [None])
def test_rate_required_for_frame_durations(fps):
    with pytest.raises(ValidationError):
        plan(step(), fps=fps)


def test_windows_in_recipe_order():
    clips = [clip(5, 5.8), clip(5.8, 6.0), clip(6, 7)]
    second = step(after_clip=1)
    assert [w.cut for w in plan(second, step(), clips=clips).transition_windows()] == [30, 24]
    with pytest.raises(ValidationError, match="overlap"):
        plan(second, step(duration_frames=8), clips=clips)


@pytest.mark.parametrize("duration", [pytest.param(6, id="transition"), pytest.param(1, id="single-frame")])
def test_preview_does_not_ignore_authored_effects(duration, tmp_path):
    edit = plan(step(duration_frames=duration))
    dest = tmp_path / "out.mp4"
    with pytest.raises(ValueError, match="clip effects or transitions"):
        build_preview_command(edit, str(dest), {})
    with pytest.raises(ValueError, match="even preview dimensions"):
        render_preview(edit, str(dest), scale_width=319)
    assert not dest.exists()
