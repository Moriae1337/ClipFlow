"""Claude clients get timed evidence while other clients keep their original media."""

import asyncio
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from clipflow.agent.mcp.server import create_server
from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.core.workspace import Workspace
from clipflow.setup import settings
from clipflow.source.catalog.catalog_cache import fingerprint_source
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.dialogue.transcript_store import save_transcript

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
    assert [(r["change"], r["at_s"]) for r in report["sound_changes"]] == [("rise", 2), ("fall", 2.1)]


@pytest.mark.parametrize("client", ["codex-mcp-client", "claude-code"])
def test_compare_uses_search_window_for_both_clients(tmp_path, client):
    (tmp_path / "sfxs").mkdir()
    sf.write(tmp_path / "base.wav", np.zeros(48000), 48000)
    pcm = np.zeros(12 * 48000)
    pcm[11 * 48000:11 * 48000 + 480] = 0.25
    pcm[11 * 48000 + 240] = 0.5
    sf.write(tmp_path / "sfxs/snap.wav", pcm, 48000)
    hit = dict(path="sfxs/snap.wav", best_window=dict(start=10.5, end=11.5), score=0.7)
    options = dict(base="base.wav", start=0, end=1, at=0.5, paths=[hit])
    parts, = replies(tmp_path, client, [("design_sound", dict(action="compare", options=options))])
    fitted = json.loads(parts[0].text)["takes"][2]
    assert abs(fitted["peak_offset_ms"]) <= 5
    if client == "claude-code":
        assert all(part.type == "text" for part in parts)
        assert json.loads(parts[-1].text)["peak_s"] == pytest.approx(0.5, abs=0.005)
    else:
        assert sum(part.type == "audio" for part in parts) == 3


@pytest.fixture
def pulse(tmp_path):
    """Pair a one-frame flash at 41/24 s with a 30 ms bass hit at 1.8 s."""
    path = tmp_path / "input/pulse.mkv"
    path.parent.mkdir()
    pcm = np.zeros((5 * 48000, 2), np.float32)
    pcm[86400:87840] = 0.5 * np.sin(2 * np.pi * 100 * np.arange(1440) / 48000)[:, None]
    sf.write(tmp_path / "hit.wav", pcm, 48000)
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "color=black:s=160x90:r=24:d=5,drawbox=color=white:t=fill:enable='eq(n,41)'",
        "-i", str(tmp_path / "hit.wav"), "-c:v", "libx264", "-c:a", "pcm_s16le", str(path),
    ], check=True)
    return path.relative_to(tmp_path).as_posix()


def reports(parts, key):
    rows = (json.loads(p.text) for p in parts if p.type == "text" and p.text.startswith("{"))
    return [row for row in rows if key in row]


def test_only_claude_brackets_the_flash_and_measures_the_delayed_hit(tmp_path, pulse, monkeypatch):
    sync = ("review_edit", dict(action="sync", options=dict(video=pulse, start=0, end=5)))
    claude, = replies(tmp_path, "Claude-Code", [sync])
    frames, = reports(claude, "frame_indices")
    assert len(frames["frame_indices"]) == 8
    assert {40, 41, 42} <= set(frames["frame_indices"])
    assert frames["visual"][frames["frame_indices"].index(41)]["mean_luma_255"] > 240
    sound, = reports(claude, "sound")
    assert sound["picture_change_s"] == pytest.approx(41 / 24, abs=0.001)
    rise, fall = sound["sound_changes"]
    assert rise["change"] == "rise" and rise["at_s"] == 1.8 and rise["bass_pct"] > 80
    assert rise["from_picture_ms"] == pytest.approx(92, abs=1)
    assert fall["change"] == "fall" and fall["at_s"] <= 1.84
    assert not any(p.type == "audio" for p in claude)

    def unexpected_scan(*args):
        pytest.fail("Other clients must not pay for a picture scan")

    monkeypatch.setattr("clipflow.agent.mcp.render_review.sync_context", unexpected_scan)
    codex, = replies(tmp_path, "codex-mcp-client", [sync])
    assert replies(tmp_path, "unknown", [sync]) == [codex]
    assert reports(codex, "frame_indices")[0]["frame_indices"] == list(range(0, 120, 15))
    assert any(p.type == "audio" for p in codex)
    assert "hearing" not in reports(codex, "start_here")[0]["start_here"]


def test_scoped_claude_sync_keeps_each_windows_clock_and_cached_words(tmp_path, pulse, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SCOPED_INSPECTION", "1")
    speech = SpeechAnalysis(file_path=pulse, duration=5, segments=[
        dict(start=0.4, end=1, text="Before."), dict(start=1.1, end=1.5, text="Wait."),
    ])
    with SourceCatalog(Workspace(tmp_path).catalog()) as db:
        save_transcript(db.connection, fingerprint_source(tmp_path / pulse), speech)
    sync = ("inspect_media", dict(action="sync", path=pulse, options=dict(ranges=[[2, 3], [1, 2]])))
    parts, = replies(tmp_path, "claude-code", [sync])
    assert "picture change" in reports(parts, "advice")[0]["advice"]
    quiet, hit = reports(parts, "sound")
    assert quiet["seconds"] == [2, 3]
    assert not {"transcript_segments", "sound_changes", "picture_change_s"}.intersection(quiet)
    assert hit["transcript_segments"] == [dict(start=1.1, end=1.5, text="Wait.")]
    assert hit["sound_changes"][0]["from_picture_ms"] == pytest.approx(92, abs=1)


def test_claude_keeps_the_grid_on_small_budgets_or_failed_scans(tmp_path, pulse, monkeypatch):
    scans = []

    def unavailable(*args, **kwargs):
        scans.append(args)
        raise ValueError("No motion data")

    monkeypatch.setattr("clipflow.sound.sfx.sound_cues.shot_cues", unavailable)
    calls = [("review_edit", dict(action="sync", options=dict(video=pulse, start=0, end=5, frames=n)))
             for n in (4, 8)]
    small, normal = replies(tmp_path, "claude-code", calls)
    assert len(scans) == 1
    assert reports(small, "frame_indices")[0]["frame_indices"] == [0, 30, 60, 90]
    assert reports(normal, "frame_indices")[0]["frame_indices"] == list(range(0, 120, 15))
    assert "from_picture_ms" not in reports(normal, "sound")[0]["sound_changes"][0]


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
