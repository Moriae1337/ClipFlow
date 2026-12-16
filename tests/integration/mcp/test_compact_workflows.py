"""Exercise compact handoffs, media delivery and delegated approvals."""

import asyncio
import base64
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.mcp.compact import create_compact_server
from clipflow.interfaces.mcp.compact_routes import ACTIONS

pytest.importorskip("mcp")
from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError


def call(server, name, **args):
    reply = asyncio.run(server.call_tool(name, args))
    return json.loads(reply[0].text)


@pytest.fixture
def server(tmp_path):
    return create_compact_server(SimpleNamespace(workspace=Workspace(tmp_path)))


def test_server_instructions_cover_delivery_and_public_tools(server):
    from clipflow.interfaces.mcp.compact_instructions import SERVER_INSTRUCTIONS

    assert server.instructions == SERVER_INSTRUCTIONS
    opening = server.instructions.split("\n", 1)[0]
    assert len(opening) <= 512
    for component in ("source dialogue", "environmental audio", "sound design", "motion treatment", "visual composition"):
        assert component in opening
    assert "user explicitly excludes" in opening
    for tool in asyncio.run(server.list_tools()):
        assert tool.name in server.instructions


def test_advanced_actions_and_schema_budget(server):
    async def run():
        tools = await server.list_tools()
        assert len(tools) == 14
        assert sum(len(t.model_dump_json(exclude_none=True)) for t in tools) < 16000
        for group, routes in ACTIONS.items():
            names = await server.call_tool("project_context", {"guide_for": group})
            listed = json.loads(names[0].text)["actions"]
            assert set(routes).issubset(listed)
            for action in listed:
                reply = await server.call_tool("project_context", {"guide_for": group, "action": action})
                assert "properties" in json.loads(reply[0].text)["options"]

    asyncio.run(run())


def test_trial_checks_and_previous_chapters():
    jobs = Mock()
    server = create_compact_server(jobs)
    request = dict(video="a.mp4", audio="a.wav", brief="Turn", chapters=[{}, {}])
    with pytest.raises(ToolError, match="index"):
        call(server, "plan_cut", **request, trial_chapter=-1)
    with pytest.raises(ToolError, match="require trial"):
        call(server, "plan_cut", **request, previous=[])
    with pytest.raises(ToolError, match="Extra inputs"):
        call(server, "plan_cut", **request, trial_chapter=0, timing={"video": "another.mp4"})
    jobs.plan_song.assert_not_called()
    jobs.plan_song.return_value = {"status": "draft"}
    assert call(server, "plan_cut", **request, trial_chapter=1)["status"] == "draft"
    jobs.try_cut.assert_not_called()
    jobs.plan_song.return_value = {"status": "ok", "chapters": [{}, {"music_start": 8, "duration": 3}]}
    jobs.try_cut.return_value = {"plan": "new", "sheets": [b"sample"], "next": "check_cut"}
    result = call(server, "plan_cut", **request, trial_chapter=1, previous=["a"], timing={"cut_times": [9]})
    jobs.try_cut.assert_called_once_with("a.mp4", None, None, "a.wav", 8, 3, previous=["a"], cut_times=[9])
    assert result["plan"] == "new"


def test_preview_and_review_keep_trial_identity():
    jobs = Mock()
    server = create_compact_server(jobs)
    jobs.apply_cut.return_value = dict(state="done", plan="rendered", look_final_args={"plans": ["a", "b"]})
    preview = call(server, "preview_edit", plans=["a", "b"], source_effects=False)
    jobs.apply_cut.assert_called_once_with(None, False, plans=["a", "b"], keep=None, duck_db=None)
    jobs.look_final.return_value = dict(status="look", ask="look_final", sheets=[b"frame"])
    frame = call(server, "review_edit", **preview["review_args"])
    assert frame["ask"] == "review_edit"
    jobs.look_final.assert_called_once_with(None, ["a", "b"], None)
    with pytest.raises(ToolError, match="options alone"):
        call(server, "review_edit", action="listen", plan="a")


@pytest.mark.parametrize("engine", ["blender", "hyperframes"])
def test_graphics_approval_cannot_be_bypassed(tmp_path, server, monkeypatch, engine):
    from clipflow.infrastructure import graphics_paths

    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / ("scene.py" if engine == "blender" else "index.html")).write_bytes(b"test")
    monkeypatch.setenv("CLIPFLOW_BLENDER_EXE", sys.executable)
    monkeypatch.setattr(graphics_paths, "hyperframes_paths", lambda: (sys.executable, sys.executable))
    seen = []

    async def decline(self, message, schema):
        seen.append(message)
        return SimpleNamespace(action="decline", data=None)

    monkeypatch.setattr(Context, "elicit", decline)
    args = dict(engine=engine, scene="scene", source_id="title", width=64, height=36, fps_num=24, duration_frames=4)
    with pytest.raises(ToolError, match="unknown"):
        call(server, "design_graphics", action="render", options=dict(args, trusted=True))
    assert not seen
    assert call(server, "design_graphics", action="render", options=args) == {
        "status": "cancelled", "reason": "confirmation_declined"
    }
    assert len(seen) == 1 and "SHA-256" in seen[0]


def test_unknown_action_and_invalid_arguments(server):
    with pytest.raises(ToolError, match="Unknown"):
        call(server, "compose_layers", action="render_graphics", options={})
    with pytest.raises(ToolError, match="missing"):
        call(server, "design_sound", action="search", options={})
    with pytest.raises(ToolError, match="exceeds|five seconds"):
        call(server, "prepare_audio", options=dict(path="v", start=0, end=6))
    with pytest.raises(ToolError, match="Environment"):
        call(server, "prepare_audio", options=dict(path="v", start=0, end=1, model="demucs"))
    with pytest.raises(ToolError, match="30 seconds"):
        call(server, "explore_motion", action="compare", options=dict(video="v", audio="a", start=0, end=16))


def test_compare_source_and_place_one_voice_without_bed(tmp_path, server, monkeypatch):
    import numpy as np
    import soundfile as sf

    from clipflow.application.editing import compact_candidates as candidates

    stems = {}
    for i, name in enumerate(("original", "speech", "demucs_vocals", "effects", "context")):
        stems[name] = name + ".wav"
        sf.write(tmp_path / stems[name], np.random.default_rng(i).normal(0, .01, (24000, 2)), 48000)
    monkeypatch.setattr(candidates, "separate_audio", lambda *args: dict(stems=stems, samples=24000, sample_rate=48000))
    options = dict(path="original.wav", start=0, end=.5, bed="context.wav")
    media = asyncio.run(server.call_tool("prepare_audio", {"options": options}))
    takes = json.loads(media[0].text)["takes"]
    assert [t["name"] for t in takes] == ["Original", "BandIt", "Demucs"]
    assert len([x for x in media if x.type == "audio" and base64.b64decode(x.data).startswith(b"RIFF")]) == 3
    track = dict(name="bed", role="ambience", events=[dict(path="context.wav", at=0, duration=.5)])
    mix = call(server, "mix_audio", options=dict(plan=dict(duration=2, tracks=[track])))
    args = dict(path=mix["plan"], expected_version=mix["audio_lock"]["version"], take=takes[2]["audio_lock"], at=1)
    with pytest.raises(ToolError, match="conflict"):
        call(server, "mix_audio", action="place", options=dict(args, expected_version="stale"))
    changed = dict(args["take"], master_sha256="0" * 64)
    with pytest.raises(ToolError, match="master has changed"):
        call(server, "mix_audio", action="place", options=dict(args, take=changed))
    placed = call(server, "mix_audio", action="place", options=args)
    child = json.loads((tmp_path / placed["path"]).read_text())
    assert [t["name"] for t in child["tracks"]] == ["bed", "Demucs", "Environment"]
    assert child["tracks"][1]["events"][0]["at"] == 1
    assert len(json.loads((tmp_path / mix["plan"]).read_text())["tracks"]) == 1
    assert call(server, "mix_audio", options=dict(plan=placed["path"]))["audio_lock"]


def test_motion_keeps_other_takes_if_interpolation_unavailable(server, monkeypatch):
    from clipflow.application.editing import time_map_render

    def render(ws, plan, width, height, fps):
        if plan.clips[0].interpolation == "film":
            raise ValueError("weights unavailable")
        return {"duration": plan.music_end - plan.music_start}

    monkeypatch.setattr(time_map_render, "render_time_map", render)
    options = dict(video="a", audio="b", start=3, end=4, interpolation="film")
    result = call(server, "explore_motion", action="compare", options=options)
    normal, slow, interpolated = result["takes"]
    assert (normal["duration"], slow["duration"]) == (1, 2)
    assert interpolated["error"] == "weights unavailable"


def test_compact_owns_handlers_without_another_server(monkeypatch, tmp_path):
    from mcp.server.fastmcp import FastMCP

    from clipflow.interfaces.mcp_server import create_server

    instances = []
    init = FastMCP.__init__

    def count(instance, *args, **kwargs):
        instances.append(instance)
        init(instance, *args, **kwargs)

    monkeypatch.setattr(FastMCP, "__init__", count)
    editor = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))

    async def check():
        async with editor.settings.lifespan(editor):
            assert len(await editor.list_tools()) == 14
            await editor.call_tool("project_context", {"guide_for": "design_sound", "action": "search"})

    asyncio.run(check())
    assert instances == [editor]


def test_private_operation_schemas_match_previous_contract(tmp_path):
    from clipflow.interfaces.mcp.compact_routes import CompactActions
    from clipflow.interfaces.mcp.tools import create_server

    async def check():
        jobs = SimpleNamespace(workspace=Workspace(tmp_path))
        reference = {tool.name: tool for tool in await create_server(jobs).list_tools()}
        actions = CompactActions(jobs)
        async with actions.lifespan(None):
            for group, routes in ACTIONS.items():
                for action, name in routes.items():
                    current = await actions.describe(group, action)
                    assert current["options"] == reference[name].inputSchema
                    assert current["description"] == reference[name].description

    asyncio.run(check())
