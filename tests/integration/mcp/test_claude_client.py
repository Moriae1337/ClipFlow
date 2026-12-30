"""Exercise Codex, Claude Code and Gemini on the same ClipFlow server."""

import asyncio
import json
from pathlib import Path

import pytest

from clipflow.setup import settings
from tests.helpers.compact import client as compact_client
from tests.helpers.paths import PROJECT_ROOT

pytest.importorskip("mcp")
from mcp.shared.memory import create_connected_server_and_client_session as connect
from mcp.types import Implementation


def test_three_clients_share_tools_but_keep_their_own_guidance(tmp_path, monkeypatch):
    server = compact_client(tmp_path)
    report = dict(duration=0.1, stems={"speech": "clip.wav"})
    monkeypatch.setattr("clipflow.sound.sound_timeline.separate_audio", lambda *args: dict(report))

    async def session(name):
        async with connect(server._mcp_server, client_info=Implementation(name=name, version="1")) as client:
            tools = (await client.list_tools()).tools
            audio = next(tool for tool in tools if tool.name == "prepare_audio")
            assert set(audio.inputSchema["properties"]["action"]["enum"]) == {
                "search", "separate", "lines", "narrate",
            }
            for index in range(2):
                options = dict(path="clip.wav", start=0, end=0.1)
                reply = await client.call_tool("prepare_audio", dict(action="separate", options=options))
                assert not reply.isError
                info, = reply.content
                result = json.loads(info.text)
                assert result["stems"] == report["stems"]
                advice = result.get("start_here")
                assert bool(advice) == (index == 0)
                if advice:
                    assert ("Codex" in advice["waiting"]) == (name == "codex")
                    assert ("hearing" in advice) == (name == "claude-code")
            return tools

    async def compare():
        codex, claude, gemini = await asyncio.gather(session("codex"), session("claude-code"), session("antigravity"))
        assert codex == claude == gemini

    asyncio.run(compare())


def replies(folder, name, calls):
    """Send calls over one connection as the named client."""
    async def session():
        server = compact_client(folder)
        async with connect(server._mcp_server, client_info=Implementation(name=name, version="1")) as client:
            return [(await client.call_tool(tool, arguments)).content for tool, arguments in calls]

    return asyncio.run(session())


def test_a_compaction_hook_repeats_the_start_and_hooks_never_use_it_up(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("CLIPFLOW_MEMORY", raising=False)
    hooks = json.loads((PROJECT_ROOT / ".claude/settings.json").read_text())["hooks"]
    assert hooks["SessionStart"][0]["matcher"] == "compact"

    def hook(event):
        handler = hooks[event][0]["hooks"][0]
        assert handler["type"] == "mcp_tool" and handler["server"] == "clipflow"
        args = json.loads(json.dumps(handler["input"]).replace("${stop_hook_active}", "false"))
        assert args["options"]["session_id"] == "${session_id}" and args["options"]["turn_id"] == "current"
        args["options"]["session_id"] = "session"
        return handler["tool"], args

    context = ("review_edit", dict(action="workflow", options=dict(op="remember")))
    calls = [hook("UserPromptSubmit"), context, context, hook("SessionStart"), context, hook("Stop")]
    sent = replies(tmp_path, "claude-code", calls)
    data = [json.loads(parts[0].text) for parts in sent]
    assert data[0] == data[3] == data[5] == {}
    assert ["start_here" in reply for reply in data] == [False, True, False, False, True, False]
    assert "Codex" not in data[1]["start_here"]["waiting"] and "hearing" in data[1]["start_here"]
    assert "repeated" not in data[1]["start_here"] and "repeated" in data[4]["start_here"]


def test_live_finds_the_server_in_each_claude_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    folder = tmp_path / "project/edit"
    folder.mkdir(parents=True)
    servers = {"mcpServers": {"clipflow": {"command": "clipflow-mcp"}}}
    assert settings.claude_status(folder) == {"connected": False}
    config = tmp_path / "home/.claude.json"
    for found, elsewhere in ((servers, True), ({"projects": {(tmp_path / "project").as_posix(): servers}}, False)):
        config.write_text(json.dumps(found), encoding="utf8")
        assert settings.claude_status(folder)["connected"]
        assert settings.claude_status(tmp_path)["connected"] is elsewhere
    config.write_text("[]", encoding="utf8")
    (tmp_path / "project/.mcp.json").write_text(json.dumps(servers), encoding="utf8")
    assert settings.claude_status(folder)["connected"]


@pytest.mark.parametrize("config", [
    "home/.gemini/config/mcp_config.json", "home/.gemini/antigravity/mcp_config.json",
    "home/.gemini/settings.json", "project/.agents/mcp_config.json", "project/.gemini/settings.json",
])
def test_gemini_status_recognizes_enabled_servers_in_scope(tmp_path, monkeypatch, config):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    path = tmp_path / config
    path.parent.mkdir(parents=True)
    folder = tmp_path / "project/output/live"
    for item in (None, {}, {"command": "python", "args": ["-m", "clipflow.interfaces.mcp_server"]},
                 {"command": "clipflow-mcp", "disabled": True}):
        path.write_text(json.dumps({"mcpServers": {"clipflow": item}}))
        assert not settings.gemini_status(folder)["connected"]
    path.write_text(json.dumps({"mcpServers": {"clipflow": {"command": "clipflow-mcp"}}}))
    assert settings.gemini_status(folder)["connected"]
    assert settings.gemini_status(tmp_path)["connected"] == config.startswith("home/")


def test_claude_skills_point_to_the_shared_ones():
    shared = {file.parent.name: file for file in (PROJECT_ROOT / ".agents/skills").glob("*/SKILL.md")}
    pointers = {file.parent.name: file for file in (PROJECT_ROOT / ".claude/skills").glob("*/SKILL.md")}
    assert shared.keys() == pointers.keys()
    for name, file in shared.items():
        text = pointers[name].read_text(encoding="utf8")
        assert text.split("---")[1] == file.read_text(encoding="utf8").split("---")[1]
        if name == "clipflow-sound-design":  # Claude cannot hear, so it has its own text.
            assert ".agents/skills" not in text and "## Listen first" in text
        else:
            assert f".agents/skills/{name}/SKILL.md" in text
