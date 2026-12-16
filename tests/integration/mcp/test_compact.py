"""Verify compact analysis workflows at the MCP boundary."""

import asyncio
import base64
import json
from unittest.mock import Mock

import pytest

from clipflow.interfaces.mcp.compact import create_compact_server

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


def test_inspect_scene_polling_and_frames():
    jobs = Mock()
    jobs.prepare_source.side_effect = [{"state": "preparing"}, {"state": "done"}, {"state": "done"}]
    jobs.look_source.side_effect = [
        {"shots": [{"speech": 0.5}], "sheets": [b"sheet"]},
        {"shots": [], "frames": None, "sheets": []},
    ]
    server = create_compact_server(jobs)
    args = dict(video="clip.mp4", start=1.5, end=4)

    async def check():
        assert {t.name for t in await server.list_tools()} == {"inspect_scene", "inspect_music", "project_context"}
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


def test_inspect_scene_invalid_range_and_failed_preparation():
    jobs = Mock()
    jobs.prepare_source.return_value = {"state": "failed", "error": "unreadable source"}
    server = create_compact_server(jobs)
    args = dict(video="clip.mp4", start=1, end=1)
    with pytest.raises(ToolError, match="end must be after start"):
        asyncio.run(server.call_tool("inspect_scene", args))
    jobs.prepare_source.assert_not_called()
    failure = asyncio.run(server.call_tool("inspect_scene", dict(args, end=2)))
    assert json.loads(failure[0].text) == jobs.prepare_source.return_value
    jobs.look_source.assert_not_called()


def test_project_context_keeps_missing_and_unchecked_distinct(monkeypatch):
    from clipflow.application.mcp import capabilities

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
    server = create_compact_server(jobs)
    response = asyncio.run(server.call_tool("project_context", {}))
    context = json.loads(response[0].text)
    discover.assert_called_once_with(jobs.workspace, False)
    assert context == dict(features=features, executables={"ffmpeg": True}, shared_sfx=None, inference_tested=False)


@pytest.mark.parametrize("bounds", [{}, {"start": 0, "end": 4.5}])
def test_inspect_music_forwards_song_seconds(bounds):
    result = {"beats": [], "onsets": [], "activity": {}} if bounds else {"duration": 40, "chapters": []}
    jobs = Mock()
    jobs.look_song.return_value = result
    server = create_compact_server(jobs)
    response = asyncio.run(server.call_tool("inspect_music", dict(audio="clip.wav", **bounds)))
    data = json.loads(response[0].text)
    jobs.look_song.assert_called_once_with("clip.wav", bounds.get("start"), bounds.get("end"))
    assert data == result


@pytest.mark.parametrize("bounds", [{"start": 0}, {"end": 2}, {"start": 3, "end": 2}, {"start": 0, "end": 31}])
def test_inspect_music_rejects_invalid_ranges(tmp_path, bounds):
    from clipflow.application.editing.agent_cut import look_song

    (tmp_path / "song.json").write_text('{"duration": 60}', encoding="utf-8")
    jobs = Mock()
    jobs.look_song.side_effect = lambda audio, start, end: look_song(audio, tmp_path, start, end)
    server = create_compact_server(jobs)
    with pytest.raises(ToolError, match="start and end"):
        asyncio.run(server.call_tool("inspect_music", dict(audio="clip.wav", **bounds)))
