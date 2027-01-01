import json
import sys
from base64 import b64decode
from pathlib import Path
from unittest.mock import MagicMock

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from clipflow.agent.mcp import routes
from clipflow.core.workspace import Workspace
from clipflow.picture.overlays import pixabay as pixabay_overlays
from clipflow.picture.overlays.files import inspect_overlay
from clipflow.picture.overlays.pixabay import search_online
from tests.helpers.compact import client
from tests.helpers.compact import report as call
from tests.helpers.paths import PROJECT_ROOT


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
        inspect_overlay(workspace, "pixabay:125", 6)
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
    preview, _, *sheets = routes.inspect_provider(workspace, asset)
    local = inspect_overlay(workspace, "tiny.mp4", 6)
    assert json.loads(preview.text)["sampled_times"] == local["sampled_times"]
    assert [b64decode(sheet.data) for sheet in sheets] == local["sheets"]
    assert requests == ["/video/tiny.mp4"]
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    with pytest.raises(ValueError, match="Available sizes"):
        routes.import_provider(workspace, asset, "large")
    routes.import_provider(workspace, asset, "tiny")
    imported = routes.import_provider(workspace, asset, "medium")
    assert requests == ["/video/tiny.mp4", "/video/medium.mp4"]
    assert imported["path"] == ".clipflow-library/overlays/pixabay/125-medium/clip.mp4"
    assert imported["display_title"] == "Glass"
    metadata = workspace.visual_asset(imported["path"]).with_name("source.json")
    assert json.loads(metadata.read_text(encoding="utf-8"))["display_title"] == "Glass"
    assert workspace.visual_asset(imported["path"]).read_bytes() == clips["medium"]
    connection.reset_mock()
    monkeypatch.delenv("PIXABAY_API_KEY")
    assert routes.import_provider(workspace, asset, "medium") == imported
    connection.assert_not_called()


def test_a_second_server_in_the_same_workspace_logs_a_warning(tmp_path, monkeypatch, caplog):
    # 2026-11-22: an older server kept running beside the restarted one, with older code.
    from clipflow.agent import mcp_server
    from clipflow.core.files import file_lock

    warning = "Another ClipFlow MCP server"
    monkeypatch.setattr(mcp_server, "create_server", lambda workspace: workspace)
    monkeypatch.setattr(mcp_server, "run_stdio", lambda server: None)
    assert mcp_server.main(["--workspace", str(tmp_path)]) == 0
    assert warning not in caplog.text
    with file_lock(tmp_path / "output" / "mcp" / "clipflow", "server"):
        assert mcp_server.main(["--workspace", str(tmp_path)]) == 0
    assert warning in caplog.text


def test_sfx_hybrid_handoff(tmp_path, monkeypatch):
    from clipflow.sound.search import search as sfx_search

    monkeypatch.setenv("CLIPFLOW_CLAP_DIR", str(tmp_path / "missing"))
    folder = tmp_path / "sounds"
    folder.mkdir()
    (folder / "click.wav").touch()

    calls = []

    def search(local, backend, query, limit, refresh, tags):
        calls.append((query, limit, refresh, tags))
        return {"matched": 1, "results": [{"path": path} for path in local.paths()]}

    from mcp.server.fastmcp.exceptions import ToolError

    server = client(tmp_path)

    def rank(**options):
        return call(server, "prepare_audio", action="search", options=dict(folders=["sounds"], limit=1, **options))

    with pytest.raises(ToolError, match="download CLAP"):
        rank(query="a click")
    with pytest.raises(ToolError, match=r"prepare_audio\.search"):
        call(server, "search_online", action="search", options=dict(provider="local", query="click"))
    monkeypatch.setattr(sfx_search, "search_index", search)
    monkeypatch.setattr(sfx_search, "ClapBackend", lambda ws: None)
    assert rank(query="a click", refresh=True)["results"][0]["path"] == "sounds/click.wav"
    rank(query="click", tags=["metal", "snap"])
    assert calls == [("a click", 1, True, None), ("click", 1, False, ["metal", "snap"])]
    with pytest.raises(ToolError, match="non-empty tag"):
        rank(query="click", tags=["  "])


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
        dict(tool="arrow", color="#FFFFFF", points=[[0.6, 0.5], [0.9, 0.5]])])
    key = live_feedback.add(folder, old, "Hold the last shot longer", 4, 8, 4 / 24, 8 / 24, sketch=drawing)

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
