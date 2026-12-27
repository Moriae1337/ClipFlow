import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from clipflow.core.contracts.plan import EditPlan, TimelineClip
from clipflow.core.contracts.time_map import TimeKeyframe, TimeMap
from clipflow.core.workspace import Workspace
from clipflow.editing.project.time_map_render import render_time_map
from tests.integration.rendering import test_mapped_renderer

media = test_mapped_renderer.media


def plan(video="input.mkv", music="music.wav", mode="off"):
    clip = TimelineClip(
        asset_path=video,
        source_start=0,
        source_end=1,
        timeline_start=0,
        timeline_end=2,
        interpolation=mode,
        time_map=TimeMap((TimeKeyframe(0, 0), TimeKeyframe(2, 1))),
    )
    return EditPlan(music_path=music, music_end=2, clips=[clip])


def test_default_and_mapped_options_round_trip():
    assert plan().model_dump()["clips"][0]["interpolation"] == "off"
    for mode in ("auto", "rife", "film"):
        original = plan(mode=mode)
        assert EditPlan.model_validate_json(original.model_dump_json()) == original
    with pytest.raises(ValidationError, match="requires a time_map"):
        TimelineClip(asset_path="a.mkv", source_start=0, source_end=2, timeline_start=0, timeline_end=2,
                     interpolation="rife")


def test_interpolated_constant_speed_becomes_a_straight_map():
    slow = dict(asset_path="input.mkv", source_start=0, source_end=1, timeline_start=0, timeline_end=2, speed=0.5)
    clip = TimelineClip.model_validate(dict(slow, interpolation="rife"))
    assert clip == plan(mode="rife").clips[0]
    assert TimelineClip.model_validate_json(clip.model_dump_json()) == clip
    assert TimelineClip.model_validate(slow).time_map is None
    with pytest.raises(ValidationError, match="does not match"):
        TimelineClip.model_validate(dict(slow, interpolation="rife", timeline_end=1.5))


def test_workspace_rejects_external_source(tmp_path):
    with pytest.raises(ValueError, match="inside"):
        render_time_map(Workspace(tmp_path), plan("../input.mkv"), 160, 90, 20)


def test_sdk_render_report_and_replayable_snapshot(media, monkeypatch):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.picture.rendering.enhance import interpolation
    from tests.helpers.operations_server import create_server

    workspace = Workspace(Path(media[0]).parent)
    server = create_server(SimpleNamespace(workspace=workspace))
    monkeypatch.setattr(interpolation, "_load", lambda name: SimpleNamespace(interpolate=lambda a, b, t: b))

    async def run():
        request = dict(plan=plan(mode="rife").model_dump(mode="json"), width=160, height=90, fps=20)
        result = await server.call_tool("render_time_map", request)
        report = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
        assert (workspace.root / report["output"]).stat().st_size > 0
        assert EditPlan.model_validate_json((workspace.root / report["plan"]).read_text()) == plan(
            mode="rife"
        )
        assert report["frame_count"] == 40
        candidate = report["editable_audio"]
        audio = json.loads((workspace.root / candidate["path"]).read_bytes())
        assert candidate["state"] == "rendered" and candidate["roles"] == ["music"]
        assert audio["tracks"][0]["events"][0]["path"] == "music.wav"
        assert report["mapped_decisions"]["rife"] == 19
        assert report["mapped_decisions"]["boundary"] == 1
        assert "effect_review" not in report

    anyio.run(run)


def test_sdk_effects_without_time_map(media):
    pytest.importorskip("mcp")
    import anyio

    from tests.helpers.operations_server import create_server

    workspace = Workspace(Path(media[0]).parent)
    server = create_server(SimpleNamespace(workspace=workspace))
    clips = [
        dict(
            asset_path="input.mkv", source_start=i, source_end=i + 1, timeline_start=i + 1, timeline_end=i + 2
        )
        for i in (0, 1)
    ]
    stack = {"effects": [{"kind": "opacity", "value": 0.5}]}

    async def run():
        for edit in (
            EditPlan(
                music_path="music.wav",
                music_start=1,
                music_end=3,
                clips=[dict(clips[0], effect_stack=stack), clips[1]],
            ),
            EditPlan(
                music_path="music.wav",
                music_start=1,
                music_end=3,
                clips=clips,
                transition_fps=20,
                transitions=[
                    dict(
                        after_clip=0,
                        duration_frames=6,
                        beat_time=2.05,
                        mode="over",
                        shortage="hold",
                        incoming=stack,
                    )
                ],
            ),
        ):
            request = dict(plan=edit.model_dump(mode="json"), width=160, height=90, fps=20)
            result = await server.call_tool("render_time_map", request)
            report = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
            assert report["frame_count"] == 40
            assert "mapped_decisions" not in report
            assert (workspace.root / report["output"]).stat().st_size > 0
            assert EditPlan.model_validate_json((workspace.root / report["plan"]).read_text()) == edit
            review = report["effect_review"]
            if edit.transitions:
                assert review["transitions"] == [
                    dict(
                        after_clip=0,
                        mode="over",
                        start_frame=18,
                        cut_frame=20,
                        end_frame_exclusive=24,
                        beat_frame=21,
                        held_tail=4,
                        held_head=2,
                        review_seconds=[0.9, 1, 1.15],
                    )
                ]
            else:
                assert review == {"clips": [{"clip": 0, "effects": ["opacity"]}], "transitions": []}

    anyio.run(run)


def test_effect_validation_before_run_creation(tmp_path):
    workspace = Workspace(tmp_path)
    clips = [
        dict(asset_path="missing.mp4", source_start=i, source_end=i + 1, timeline_start=i, timeline_end=i + 1)
        for i in (0, 1)
    ]
    fields = dict(music_path="missing.wav", music_end=2, clips=clips)
    for stack in (None, {"effects": []}):
        clips[0]["effect_stack"] = stack
        with pytest.raises(ValueError, match="time_map"):
            render_time_map(workspace, EditPlan(**fields), 160, 90, 20)
    edit = EditPlan(**fields, transition_fps=30, transitions=[dict(after_clip=0, duration_frames=6)])
    with pytest.raises(ValueError, match="transition_fps"):
        render_time_map(workspace, edit, 160, 90, 20)
    clips[0].update(
        asset_path="../outside.mp4", effect_stack={"effects": [{"kind": "opacity", "value": 0.5}]}
    )
    with pytest.raises(ValueError, match="inside"):
        render_time_map(workspace, EditPlan(**fields), 160, 90, 20)
    assert not (tmp_path / "output").exists()
