"""Claude Code gets the same guidance as Codex, and measurements where its model cannot hear."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.setup import settings

pytest.importorskip("mcp")
from mcp.shared.memory import create_connected_server_and_client_session as connect
from mcp.types import Implementation

ROOT = Path(__file__).resolve().parents[3]


def replies(folder, name, calls):
    """Send calls over one connection as the named client."""
    async def session():
        server = create_server(SimpleNamespace(workspace=Workspace(folder)))
        async with connect(server._mcp_server, client_info=Implementation(name=name, version="1")) as client:
            return [(await client.call_tool(tool, arguments)).content for tool, arguments in calls]

    return asyncio.run(session())


def test_only_a_client_that_hears_receives_sound(tmp_path):
    pcm = np.zeros((48000 * 3, 2), np.float32)
    pcm[96000:100800] = 0.5
    sf.write(tmp_path / "hit.wav", pcm, 48000)
    listen = ("review_edit", dict(action="listen", options=dict(path="hit.wav", start=1, end=3)))
    (codex,), (claude,) = (replies(tmp_path, name, [listen]) for name in ("codex-mcp-client", "claude-code"))
    assert [part.type for part in codex if part.type != "text"] == ["audio"]
    assert all(part.type == "text" for part in claude)
    report = next(data for part in claude if (data := json.loads(part.text)).get("sound"))
    assert report["sound"] == "measured, not heard" and report["seconds"] == [1, 3]
    # Quiet intervals use the file clock, so the hit at 2.0 to 2.1 s is the gap between them.
    assert [round(edge, 2) for pair in report["quiet_intervals_s"] for edge in pair] == [1.0, 2.0, 2.1, 3.0]


def test_a_compaction_hook_repeats_the_start_and_hooks_never_use_it_up(tmp_path):
    def hook(event):
        return ("review_edit", dict(action="workflow", options=dict(
            op="event", event=event, session_id="session", turn_id="turn")))

    context = ("project_context", dict(guide_for="mix_audio"))
    sent = replies(tmp_path, "claude-code", [hook("UserPromptSubmit"), context, context, hook("SessionStart"), context])
    data = [json.loads(parts[0].text) for parts in sent]
    assert list(data[0]) == ["hookSpecificOutput"] and data[3] == {}
    assert ["start_here" in reply for reply in data] == [False, True, False, False, True]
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


def test_claude_skills_point_to_the_shared_ones():
    shared = {file.parent.name: file for file in (ROOT / ".agents/skills").glob("*/SKILL.md")}
    pointers = {file.parent.name: file for file in (ROOT / ".claude/skills").glob("*/SKILL.md")}
    assert shared.keys() == pointers.keys()
    for name, file in shared.items():
        text = pointers[name].read_text(encoding="utf8")
        assert text.split("---")[1] == file.read_text(encoding="utf8").split("---")[1]
        if name == "clipflow-sound-design":  # Claude cannot hear, so it has its own text.
            assert ".agents/skills" not in text and "## Listen first" in text
        else:
            assert f".agents/skills/{name}/SKILL.md" in text
