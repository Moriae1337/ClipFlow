"""Check editable plans, transition timing, chapter joins and preview safety."""


import pytest
from pydantic import ValidationError

from clipflow.core.contracts.effects.effect_stack import EffectStack, OpacityEffect
from clipflow.core.contracts.plan import EditPlan, PlanTransition, TimelineClip
from clipflow.editing.project.project_join import join_edit_plans
from clipflow.picture.rendering.commands import build_preview_command
from clipflow.picture.rendering.renderer import render_preview


def clip(start, end, **options):
    return TimelineClip(
        asset_path="shot.mp4",
        source_start=1,
        source_end=1 + (end - start) * options.get("speed", 1),
        timeline_start=start,
        timeline_end=end,
        **options,
    )


def plan(*steps, start=5, fps=30, clips=None):
    return EditPlan(
        music_path="song.wav",
        music_start=start,
        music_end=start + 2,
        clips=clips if clips is not None else [clip(start, start + 1), clip(start + 1, start + 2)],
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


def test_join_reindexes_without_moving_song_beats_or_mutating_chapter():
    a = plan(start=3, fps=None)
    stack = EffectStack(effects=(OpacityEffect(value=0.2),))
    b = plan(PlanTransition(**step(beat_time=6)), clips=[clip(5, 6), clip(6, 7, effect_stack=stack)])
    result = join_edit_plans([b, a])
    assert result.clips[3].effect_stack == stack
    assert b.transitions[0].after_clip == 0
    assert result.transitions[0].after_clip == 2
    assert result.transitions[0].beat_time == 6
    assert result.transition_windows()[0].cut == 90
    assert EditPlan.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValueError, match="transition_fps"):
        join_edit_plans([plan(step(), start=3, fps=60), b])


@pytest.mark.parametrize("kind", ["transition"])
def test_preview_does_not_ignore_authored_effects(kind, tmp_path):
    edit = (
        plan(step())
        if kind == "transition"
        else plan(fps=None, clips=[clip(5, 7, effect_stack={"effects": [{"kind": "opacity", "value": 0.5}]})])
    )
    dest = tmp_path / "out.mp4"
    with pytest.raises(ValueError, match="clip effects or transitions"):
        build_preview_command(edit, str(dest), {})
    with pytest.raises(ValueError, match="even preview dimensions"):
        render_preview(edit, str(dest), scale_width=319)
    assert not dest.exists()
