"""Verify compact analysis workflows at the MCP boundary."""

import asyncio
import base64
import json
from unittest.mock import Mock

import pytest

from clipflow.agent.mcp.server import create_server

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


def test_inspect_scene_polling_and_frames():
    jobs = Mock()
    jobs.prepare_source.side_effect = [{"state": "preparing"}, {"state": "done"}, {"state": "done"}]
    jobs.look_source.side_effect = [
        {"shots": [{"speech": 0.5}], "sheets": [b"sheet"]},
        {"shots": [], "frames": None, "sheets": []},
    ]
    server = create_server(jobs)
    args = dict(video="clip.mp4", start=1.5, end=4)

    async def check():
        assert {t.name for t in await server.list_tools()} == {
            "inspect_scene", "inspect_music", "project_context", "plan_cut", "check_cut",
            "prepare_audio", "design_sound", "mix_audio", "explore_motion", "design_graphics",
            "compose_layers", "preview_edit", "review_edit", "export_edit", "search_online",
        }
        pending = await server.call_tool("inspect_scene", args)
        assert json.loads(pending[0].text) == {"state": "preparing"}
        jobs.look_source.assert_not_called()
        ready = await server.call_tool("inspect_scene", args)
        jobs.look_source.assert_called_once_with("clip.mp4", 1.5, 4, include_frames=True)
        assert json.loads(ready[0].text) == {"shots": [{"speech": 0.5}]}
        assert ready[2].mimeType == "image/jpeg"
        assert base64.b64decode(ready[2].data) == b"sheet"
        metadata = await server.call_tool("inspect_scene", dict(args, include_frames=False))
        jobs.look_source.assert_called_with("clip.mp4", 1.5, 4, include_frames=False)
        assert len(metadata) == 1 and json.loads(metadata[0].text)["frames"] is None

    asyncio.run(check())


@pytest.mark.parametrize("options", [
        {"start": 1},
    ])
def test_scene_requires_a_range_or_a_visible_shot(options):
    jobs = Mock()
    server = create_server(jobs)
    with pytest.raises(ToolError, match="shot ID|end must be after start"):
        asyncio.run(server.call_tool("inspect_scene", dict(video="clip.mp4", **options)))
    jobs.prepare_source.assert_not_called()
    jobs.look_shot.assert_not_called()


def test_story_plan_preserves_chapters_and_reports_problems():
    jobs = Mock()
    jobs.plan_song.return_value = {"status": "problems", "problems": ["missing shot"]}
    server = create_server(jobs)
    chapters = [{"music_start": 1, "duration": 3, "source": [0, 9], "moments": [{"shot": "abc"}]}]
    args = dict(video="clip.mp4", audio="clip.wav", brief="turn", chapters=chapters, why="excerpt")
    response = asyncio.run(server.call_tool("plan_cut", args))
    jobs.plan_song.assert_called_once_with("clip.mp4", "clip.wav", "turn", chapters, "excerpt")
    assert json.loads(response[0].text) == jobs.plan_song.return_value
    jobs.try_cut.assert_not_called()


def test_check_cut_returns_sheets_and_preserves_unresolved_speech():
    jobs = Mock()
    problem = {"status": "problems", "problems": ["silent"]}
    jobs.check_cut.side_effect = [{"clip": 0, "sheets": [b"review"]}, problem]
    server = create_server(jobs)
    args = dict(plan="trial.edit_plan.json")
    first = asyncio.run(server.call_tool("check_cut", args))
    jobs.check_cut.assert_called_once_with(args["plan"], None)
    assert json.loads(first[0].text) == {"clip": 0}
    assert base64.b64decode(first[2].data) == b"review"
    answer = {"speech": "silent"}
    result = asyncio.run(server.call_tool("check_cut", dict(args, answer=answer)))
    jobs.check_cut.assert_called_with(args["plan"], answer)
    assert json.loads(result[0].text) == problem


def test_project_context_keeps_missing_and_unchecked_distinct(monkeypatch):
    from clipflow.agent import capabilities

    jobs = Mock()
    features = {
        "whisper": {"weights_checked": False},
        "demucs": {"missing_modules": ["demucs"]},
        "bandit": {"weights": {"bandit": "missing"}},
        "clap": {"weights": {"clap": "present"}},
        "interpolation": {"weights": {"rife": "present", "film": "missing"}},
        "blender": {"configured": False},
        "hyperframes": {"configured": True, "runtime_verified": False},
    }
    discover = Mock(return_value=dict(features=dict(features, segmentation={}),
                                      executables={"ffmpeg": True}, shared_sfx_folder=None))
    monkeypatch.setattr(capabilities, "get_capabilities", discover)
    server = create_server(jobs)
    response = asyncio.run(server.call_tool("project_context", {}))
    context = json.loads(response[0].text)
    discover.assert_called_once_with(jobs.workspace, False)
    vfx, services = context.pop("vfx"), context.pop("services")
    assert all("state" in service for service in services.values())
    assert "compose_layers.catalog" in vfx and "audition" in vfx
    assert context == dict(features=features, executables={"ffmpeg": True}, shared_sfx=None, inference_tested=False)


@pytest.mark.parametrize("bounds", [{}])
def test_inspect_music_forwards_song_seconds(bounds):
    result = {"beats": [], "onsets": [], "activity": {}} if bounds else {"duration": 40, "chapters": []}
    jobs = Mock()
    jobs.look_song.return_value = result
    server = create_server(jobs)
    response = asyncio.run(server.call_tool("inspect_music", dict(audio="clip.wav", **bounds)))
    data = json.loads(response[0].text)
    jobs.look_song.assert_called_once_with("clip.wav", bounds.get("start"), bounds.get("end"))
    assert data == result


def test_long_music_range_is_split_into_windows():
    jobs = Mock()
    jobs.look_song.side_effect = lambda audio, start, end: {"range": [start, end]}
    server = create_server(jobs)
    for end, expected in [(44, [[0, 30], [30, 44]]), (90, [[0, 30], [30, 60], [60, 90]])]:
        reply = asyncio.run(server.call_tool("inspect_music", dict(audio="clip.wav", start=0, end=end)))
        assert [row["range"] for row in json.loads(reply[0].text)["windows"]] == expected


def test_harmless_scene_arguments_are_accepted(monkeypatch):
    from clipflow.agent.mcp.routes import RoutedActions

    calls = []

    async def record(self, tool, action, options):
        calls.append((action, options))
        return {}

    jobs = Mock()
    jobs.prepare_source.return_value = {"state": "done"}
    jobs.look_shot.return_value = {"shot": "abc", "sheets": []}
    monkeypatch.setattr(RoutedActions, "call", record)
    server = create_server(jobs)
    asyncio.run(server.call_tool("inspect_scene", dict(video="clip.mp4", shot="abc", table=True)))
    jobs.look_shot.assert_called_once()
    lines = dict(video="clip.mp4", action="lines", start=2, end=5)
    asyncio.run(server.call_tool("inspect_scene", lines))
    asyncio.run(server.call_tool("inspect_scene", dict(lines, options={"start": 2, "end": 5})))
    assert calls == [("lines", {"start": 2, "end": 5, "video": "clip.mp4"})] * 2
    calls.clear()
    asyncio.run(server.call_tool("inspect_scene", dict(lines, table=True, include_frames=False, wait_seconds=9)))
    jobs.prepare_source.assert_called_with("clip.mp4", wait_seconds=9)
    assert calls == [("lines", {"start": 2, "end": 5, "video": "clip.mp4"})]
    jobs.prepare_source.return_value = {"state": "preparing"}
    pending = asyncio.run(server.call_tool("inspect_scene", dict(lines, wait_seconds=9)))
    assert "preparing" in str(pending) and len(calls) == 1
    with pytest.raises(ToolError, match="Give start once"):
        asyncio.run(server.call_tool("inspect_scene", dict(lines, options={"start": 3})))


def test_missing_fields_are_named_once_in_plain_words():
    jobs = Mock()
    jobs.look_source.side_effect = KeyError("pages")
    jobs.prepare_source.return_value = {"state": "done"}
    server = create_server(jobs)
    plan = dict(video="clip.mp4", audio="clip.wav", brief="turn", chapters=[{"music_start": 1, "duration": 3}])
    with pytest.raises(ToolError, match=r"^Error executing tool plan_cut: Each chapter needs .* Missing: source\.$"):
        asyncio.run(server.call_tool("plan_cut", plan))
    with pytest.raises(ToolError, match="^Error executing tool inspect_scene: Missing field or unknown name 'pages'"):
        asyncio.run(server.call_tool("inspect_scene", dict(video="clip.mp4", start=0, end=1)))


def test_shot_table_covers_the_whole_source_by_default():
    jobs = Mock()
    jobs.prepare_source.return_value = {"state": "done"}
    jobs.source_seconds.return_value = 1440.5
    jobs.look_source.return_value = {"shots": [], "sheets": []}
    server = create_server(jobs)
    asyncio.run(server.call_tool("inspect_scene", dict(video="clip.mp4", table=True, include_frames=False)))
    jobs.look_source.assert_called_once_with("clip.mp4", 0, 1440.5, include_frames=False)
