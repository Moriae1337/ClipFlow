"""Official MCP clients can drive edits and receive native image content."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from clipflow.agent import media_tools
from clipflow.picture.overlays.local_overlays import LocalOverlays, inspect_overlay
from clipflow.picture.overlays.pixabay import search_online
from tests.helpers.paths import PROJECT_ROOT

pytest.importorskip("mcp", reason="Protocol checks require the optional MCP extra")

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from clipflow.core.workspace import Workspace
from clipflow.picture.overlays import pixabay as pixabay_overlays
from tests.helpers.operations_server import create_server


async def _call(server, tool, **args):
    r = await server.call_tool(tool, args)
    return r[1] if isinstance(r, tuple) else json.loads(r[0].text)


def test_capabilities_distinguish_packages_from_weights(tmp_path, monkeypatch):
    from clipflow.agent import capabilities

    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path))
    probes = []

    def find_spec(name):
        probes.append(name)
        return None if name == "torch" else object()

    monkeypatch.setattr(capabilities, "find_spec", find_spec)
    (tmp_path / "rife46.bin").write_bytes(b"fixture")
    workspace = Workspace(tmp_path)
    report = capabilities.get_capabilities(workspace)
    assert len(probes) == len(set(probes))
    assert report["cuda"] is None
    assert report["features"]["interpolation"] == {
        "missing_modules": ["torch"],
        "weights": {"rife": "present", "film": "missing"},
    }
    monkeypatch.setattr(capabilities, "find_spec", lambda name: object())
    assert capabilities.get_capabilities(workspace)["features"]["interpolation"]["missing_modules"] == []


def test_hyperframes_capabilities_do_not_launch_programs(tmp_path, monkeypatch):
    from clipflow.agent.capabilities import get_capabilities

    ws = Workspace(tmp_path)
    monkeypatch.delenv("CLIPFLOW_NODE_EXE", raising=False)
    monkeypatch.delenv("CLIPFLOW_HYPERFRAMES_CLI", raising=False)
    monkeypatch.setattr("subprocess.Popen", lambda *args, **kwargs: pytest.fail("Unexpected process"))
    features = get_capabilities(ws)["features"]
    missing = features["hyperframes"]
    assert not missing["configured"] and "CLIPFLOW_NODE_EXE" in missing["reason"]

    for name, filename in (("CLIPFLOW_NODE_EXE", "node.exe"), ("CLIPFLOW_HYPERFRAMES_CLI", "cli.mjs")):
        path = tmp_path / filename
        path.touch()
        monkeypatch.setenv(name, str(path))
    configured = get_capabilities(ws)["features"]["hyperframes"]
    assert configured["configured"] and not configured["runtime_verified"]
    assert configured["profiles"] == ["lossless", "prores"]
    assert configured["supports_parameters"]


@pytest.fixture
def pixabay_connection(monkeypatch):
    connection = MagicMock()
    monkeypatch.setattr(pixabay_overlays, "HTTPSConnection", connection)
    response = connection.return_value.getresponse.return_value
    response.status = 200
    return connection, response


def test_pixabay_search_is_explicit_cached_and_redacted(tmp_path, monkeypatch, pixabay_connection):
    connection, response = pixabay_connection
    response.read.return_value = json.dumps({"totalHits": 7, "hits": [{
        "id": 125, "tags": "glass", "user": "artist", "duration": 4,
        "videos": {"large": {"url": "", "size": 0},
                   "small": {"url": "https://cdn.pixabay.com/video/sample.mp4",
                             "width": 640, "height": 360, "size": 1024}},
    }]}).encode()
    workspace = Workspace(tmp_path)
    def search(provider, query):
        return search_online(workspace, provider, query, 1, 5)

    monkeypatch.delenv("PIXABAY_API_KEY", raising=False)
    with pytest.raises(ValueError, match="PIXABAY_API_KEY"):
        search("pixabay", "glass")
    secret = "fixture-private-key"
    monkeypatch.setenv("PIXABAY_API_KEY", secret)
    with pytest.raises(ValueError):
        search("pixabay", r"C:\clips\glass.mp4")
    with pytest.raises(ValueError):
        LocalOverlays(workspace).inspect("pixabay:125", 6)
    connection.assert_not_called()
    cold = search("pixabay", "glass")
    item = cold["results"][0]
    assert cold["next_page"] == 2 and item["asset_id"] == "pixabay:125"
    assert item["source_url"].endswith("/id-125/") and set(item["variants"]) == {"small"}
    cache, = tmp_path.rglob("*.json")
    for age in (-0.01, 0, 86399):
        monkeypatch.setattr(pixabay_overlays, "time", lambda age=age: cache.stat().st_mtime + age)
        assert search("pixabay", "glass") == cold
        assert connection.return_value.request.call_count == 1
    assert secret not in cache.read_text(encoding="utf-8")
    monkeypatch.setattr(pixabay_overlays, "time", lambda: cache.stat().st_mtime + 86400)
    response.status = 429
    with pytest.raises(RuntimeError, match="rate limit") as error:
        search("pixabay", "glass")
    assert secret not in str(error.value)
    assert connection.return_value.request.call_count == 2


def test_pixabay_media_preview_import_and_reuse(tmp_path, monkeypatch, pixabay_connection):
    import subprocess
    from io import BytesIO

    monkeypatch.setenv("PIXABAY_API_KEY", "fixture-private-key")
    variants, clips = {}, {}
    for name, width in (("tiny", 64), ("medium", 160)):
        path = tmp_path / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        f"testsrc2=s={width}x{width // 2}:r=6:d=1", "-c:v", "libx264", str(path)], check=True)
        clips[name] = path.read_bytes()
        # The live API declares slightly more bytes than the CDN serves.
        variants[name] = {"width": width, "height": width // 2, "size": len(clips[name]) + 97,
                          "url": f"https://cdn.pixabay.com/video/{name}.mp4"}
    connection, response = pixabay_connection
    requests = []

    def serve(method, url):
        if url.startswith("/api/"):
            response.getheader.return_value = None
            response.read.side_effect = BytesIO(json.dumps({"hits": [{
                "id": 125, "user": "artist", "tags": "glass", "duration": 1, "videos": variants,
            }], "totalHits": 1}).encode()).read
        else:
            requests.append(url)
            response.getheader.return_value = str(len(clips[Path(url).stem]))
            response.read.side_effect = BytesIO(clips[Path(url).stem]).read

    connection.return_value.request.side_effect = serve
    workspace = Workspace(tmp_path)
    asset = "pixabay:125"
    preview = media_tools.inspect_provider_overlay(workspace, asset)
    local = inspect_overlay(workspace, "tiny.mp4", 6)
    assert preview["sampled_times"] == local["sampled_times"] and preview["sheets"] == local["sheets"]
    assert requests == ["/video/tiny.mp4"]
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    with pytest.raises(ValueError, match="Available sizes"):
        media_tools.import_provider_overlay(workspace, asset, "large")
    media_tools.import_provider_overlay(workspace, asset, "tiny")
    imported = media_tools.import_provider_overlay(workspace, asset, "medium")
    assert requests == ["/video/tiny.mp4", "/video/medium.mp4"]
    assert imported["path"] == ".clipflow-library/overlays/pixabay/125-medium/clip.mp4"
    assert imported["display_title"] == "Glass"
    metadata = workspace.visual_asset(imported["path"]).with_name("source.json")
    assert json.loads(metadata.read_text(encoding="utf-8"))["display_title"] == "Glass"
    assert workspace.visual_asset(imported["path"]).read_bytes() == clips["medium"]
    connection.reset_mock()
    monkeypatch.delenv("PIXABAY_API_KEY")
    assert media_tools.import_provider_overlay(workspace, asset, "medium") == imported
    connection.assert_not_called()


def test_a_second_server_in_the_same_workspace_logs_a_warning(tmp_path, monkeypatch, caplog):
    # 2026-11-22: an older server kept running beside the restarted one, with older code.
    from clipflow.agent import mcp_server
    from clipflow.core.file_lock import file_lock

    warning = "Another ClipFlow MCP server"
    monkeypatch.setattr(mcp_server, "create_server", lambda workspace: workspace)
    monkeypatch.setattr(mcp_server, "run_stdio", lambda server: None)
    assert mcp_server.main(["--workspace", str(tmp_path)]) == 0
    assert warning not in caplog.text
    with file_lock(tmp_path / "output" / "mcp" / "clipflow", "server"):
        assert mcp_server.main(["--workspace", str(tmp_path)]) == 0
    assert warning in caplog.text


def test_sfx_hybrid_handoff(tmp_path, monkeypatch):
    from clipflow.sound.sfx import sound_search

    monkeypatch.setenv("CLIPFLOW_CLAP_DIR", str(tmp_path / "missing"))
    folder = tmp_path / "sounds"
    folder.mkdir()
    (folder / "click.wav").touch()

    calls = []

    def search(local, query, limit, refresh, tags):
        calls.append((query, limit, refresh, tags))
        return {"method": "hybrid", "results": [{"path": path} for path in local.paths()]}

    async def check():
        server = create_server(workspace)
        args = {"folders": ["sounds"], "limit": 1}
        from mcp.server.fastmcp.exceptions import ToolError

        with pytest.raises(ToolError, match="download CLAP"):
            await server.call_tool("rank_sfx", dict(args, query="a click"))
        with pytest.raises(ToolError, match=r"prepare_audio\.search"):
            await server.call_tool("search_provider", {"provider": "local", "query": "click"})
        monkeypatch.setattr(sound_search, "search_index", search)
        ranked = await _call(server, "rank_sfx", **args, query="a click", refresh=True)
        assert ranked["results"][0]["path"] == "sounds/click.wav"
        await server.call_tool("rank_sfx", dict(args, query="click", tags=["metal", "snap"]))
        assert calls == [("a click", 1, True, None), ("click", 1, False, ["metal", "snap"])]
        with pytest.raises(ToolError, match="non-empty tag"):
            await server.call_tool("rank_sfx", dict(args, query="click", tags=["  "]))

    workspace = Workspace(tmp_path)
    anyio.run(check)


def test_live_notes_reach_an_mcp_agent_and_its_reply_reaches_the_viewer(tmp_path):
    """A viewer note travels over stdio to the agent; its reply is linked to the version it published."""
    import os
    import subprocess

    from clipflow.live.edits.versions import publish, session_files
    from clipflow.live.review import feedback as live_feedback

    def movie(name):
        path = tmp_path / name
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24:duration=1",
                        "-c:v", "libx264", str(path)], check=True)
        return path

    folder = tmp_path / "output/live"
    publish(movie("one.mp4"), folder, why="A test version for the Live replay.")
    old = next(iter(session_files(folder)))
    drawing = dict(frame=6, seconds=6 / 24, marks=[
        dict(tool="pen", points=[[0.2, 0.2], [0.4, 0.2], [0.4, 0.5], [0.2, 0.2]]),
        dict(tool="arrow", color="white", points=[[0.6, 0.5], [0.9, 0.5]])])
    key = live_feedback.add(folder, old, "Hold the last shot longer", 4, 8, 4 / 24, 8 / 24, {}, sketch=drawing)

    def payload(result):
        assert not result.isError, result.content
        return json.loads(result.content[0].text)

    async def check():
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-c", "from clipflow.agent.mcp_server import main; main()",
                  "--workspace", str(tmp_path)],
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
            cwd=str(PROJECT_ROOT),
        )
        with anyio.fail_after(60), (tmp_path / "server-stderr.log").open("w", encoding="utf-8") as errlog:
            async with stdio_client(parameters, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    ask = dict(action="workflow", options=dict(op="feedback"))
                    listed = await session.call_tool("review_edit", ask)
                    note, = payload(listed)["feedback"]["items"]
                    assert note["sketch"] == dict(frame=6, seconds=0.25, sheet=1, marks=[
                        {"tool": "pen", "color": "#FF4D8D", "box": [0.2, 0.2, 0.4, 0.5]},
                        {"tool": "arrow", "color": "#FFFFFF", "from": [0.6, 0.5], "to": [0.9, 0.5]}])
                    assert [part.type for part in listed.content] == ["text", "text", "image"]
                    assert note["id"] == key and note["text"] == "Hold the last shot longer"
                    publish(movie("two.mp4"), folder, why="A test version for the Live replay.")
                    reply = dict(op="feedback", id=key, version=note["version"], status="addressed",
                                 reply="Held the last shot for 12 more frames.")
                    payload(await session.call_tool("review_edit", dict(action="workflow", options=reply)))
                    assert len((await session.call_tool("review_edit", ask)).content) == 1  # Answered: no picture again.

    anyio.run(check)
    newest = list(session_files(folder))[-1]
    assert live_feedback.answered(folder) == {key: newest}
    note, = live_feedback.notes(folder)
    assert note["status"] == "addressed" and note["reply"].startswith("Held the last shot")
