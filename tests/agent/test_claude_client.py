import asyncio
import json

from mcp.shared.memory import create_connected_server_and_client_session as connect
from mcp.types import Implementation

from tests.helpers.compact import client as compact_client
from tests.helpers.paths import PROJECT_ROOT


def test_three_clients_share_tools_but_keep_their_own_guidance(tmp_path, monkeypatch):
    server = compact_client(tmp_path)
    report = dict(duration=0.1, stems={"speech": "clip.wav"})
    monkeypatch.setattr("clipflow.sound.separation.separate.separate_audio", lambda *args: dict(report))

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
