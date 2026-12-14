"""Check editable plans, transition timing, chapter joins and preview safety."""

import json

import pytest
from pydantic import ValidationError

from clipflow.application.editing.join import join_edit_plans
from clipflow.contracts.effect_stack import EffectStack, OpacityEffect, TransformEffect
from clipflow.contracts.plan import EditPlan, PlanTransition, TimelineClip
from clipflow.contracts.scalar_curve import ScalarCurve, ScalarHandle, ScalarKey
from clipflow.contracts.time_map import TimeKeyframe, TimeMap
from clipflow.contracts.transition import Transition
from clipflow.rendering.renderer import build_preview_command, render_preview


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


def test_legacy_fields_omitted():
    old = plan(fps=None)
    assert set(old.model_dump()) == {"music_path", "music_start", "music_end", "clips", "dialogue_overlays"}
    assert "effect_stack" not in old.model_dump_json()
    assert EditPlan.model_validate_json(old.model_dump_json()) == old
    assert old.transition_windows() == ()


def test_schema_and_order_survive_edit_and_reload():
    scale = ScalarCurve(
        keys=(
            ScalarKey(at=0, value=1, outgoing=ScalarHandle(value=1, influence=51)),
            ScalarKey(at=1, value=1.8),
        )
    )
    stack = EffectStack(
        effects=(OpacityEffect(value=0.75), TransformEffect(scale=scale), OpacityEffect(value=0.5))
    )
    mapping = TimeMap((TimeKeyframe(0, 1), TimeKeyframe(1, 2)))
    original = plan(
        Transition(**step(incoming=stack)),
        clips=[clip(5, 6, speed=2, effect_stack=stack), clip(6, 7, time_map=mapping, interpolation="auto")],
    )
    data = json.loads(original.model_dump_json())
    assert EditPlan.model_validate(data) == original
    data["transitions"][0]["incoming"]["effects"][0]["value"] = 0.2
    edited = EditPlan.model_validate(data)
    assert edited.transitions[0].incoming.effects[0].value == 0.2
    assert edited.clips[0].effect_stack == stack
    assert edited.clips[1].time_map == mapping
    assert edited.clips[1].interpolation == "auto"
    assert edited.total_visual_duration == 2
    schema = EditPlan.model_json_schema()
    assert "transitions" in schema["properties"]
    assert "effect_stack" in schema["$defs"]["TimelineClip"]["properties"]


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_beat_uses_song_seconds(fps):
    edit = plan(step(beat_time=6 + 1 / fps), fps=fps)
    w = EditPlan.model_validate_json(edit.model_dump_json()).transition_windows()[0]
    assert (w.start, w.cut, w.end) == (fps - 2, fps, fps + 4)
    assert w.progress(fps + 1) == 0.5
    assert w.sources(fps) == (None, fps)


@pytest.mark.parametrize("fps", [None, True, 0, -1, 29.97, "30"])
def test_rate_required_for_frame_durations(fps):
    with pytest.raises(ValidationError):
        plan(step(), fps=fps)


@pytest.mark.parametrize(
    "args",
    [
        {"after_clip": 1},
        {"beat_time": 0},
        {"beat_time": float("inf")},
        {"beat_time": 5.3},
        {"beat_time": True},
        {"right_head": -1},
        {"left_tail": 1.5},
        {"beat_frame": 30},
        {"incoming": {"effects": [{"kind": "unknown"}]}},
    ],
)
def test_bad_step(args):
    with pytest.raises(ValidationError):
        plan(step(**args))


def test_over_requires_explicit_handles_or_hold():
    recipe = step(mode="over", left_tail=2, right_head=3)
    with pytest.raises(ValidationError, match="tail=1"):
        plan(recipe)
    w = plan({**recipe, "shortage": "hold"}).transition_windows()[0]
    assert (w.held_head, w.held_tail) == (0, 1)
    assert w.sources(32) == (31, 32)
    assert plan({**recipe, "left_tail": 3}).transition_windows()[0].sources(32) == (32, 32)


def test_duplicate_even_if_windows_touch():
    with pytest.raises(ValidationError, match="duplicate"):
        plan(step(alignment="end"), step(alignment="start"))


@pytest.mark.parametrize(
    "intervals",
    [
        [(5, 6), (6.01, 7)],
        [(6, 7), (5, 6)],
        [(5, 6.2), (6, 7)],
        [(5, 5.001), (5.001, 7)],
        [(4.9, 6), (6, 7)],
        [(5, 6), (6, 7.1)],
    ],
)
def test_invalid_clip_layout(intervals):
    with pytest.raises(ValidationError):
        plan(step(), clips=[clip(a, b) for a, b in intervals])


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


@pytest.mark.parametrize("kind", ["clip", "transition"])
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
