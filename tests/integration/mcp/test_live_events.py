"""Verify the compact dispatch observer and native preview using real editor calls."""

import asyncio
import json
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from clipflow.agent.mcp.live_events import Observation, observe
from clipflow.core.workspace import Workspace
from clipflow.live import presence as live_windows
from tests.helpers.compact import client, event, render, respond, review
from tests.helpers.evidence import make_movie


@pytest.fixture
def active(tmp_path, monkeypatch):
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    monkeypatch.setattr(live_windows, "writer", lambda folder, **kwargs: nullcontext(True))
    return folder


def events(folder):
    return json.loads((folder / ".activity.json").read_text())


def test_all_tools_report_even_validation_failures(active, editor):
    from mcp.server.fastmcp.exceptions import ToolError

    async def exercise():
        tools = await editor.list_tools()
        assert len(tools) == 4
        for tool in tools:
            with pytest.raises(ToolError):
                await editor.call_tool(tool.name, {"action": "PRIVATE_ARGUMENT"})
            start, end = events(active)[-2:]
            assert start["route"].split(".")[0] == tool.name
            assert start["call"] == end["call"]
            assert start["phase"] == "started"
            assert end["phase"] == "failed"
        assert len(events(active)) == 2 * len(tools)
        assert "PRIVATE_ARGUMENT" not in (active / ".activity.json").read_text()

    asyncio.run(exercise())


def test_cancel_and_inflight_events(tmp_path, active):
    async def exercise():
        started = asyncio.Event()

        async def pending(name, args):
            started.set()
            await asyncio.Future()

        task = asyncio.create_task(
            observe(Workspace(tmp_path), pending, "prepare_audio", {"video": "private.mp4"})
        )
        await started.wait()
        assert events(active)[0]["phase"] == "started"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events(active)[-1]["phase"] == "cancelled"
        assert "private" not in (active / ".activity.json").read_text()

    asyncio.run(exercise())


def test_inactive_or_broken_viewer_preserves_result(tmp_path, monkeypatch):
    workspace = Workspace(tmp_path)
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    result = {"state": "done", "private": "do not serialize"}

    async def invoke(name, args):
        return result

    for broken in (False, True):
        if broken:

            def fail(folder, **kwargs):
                raise OSError("Unavailable")

            monkeypatch.setattr(live_windows, "writer", fail)
        assert asyncio.run(observe(workspace, invoke, "edit_visuals", {"action": "render"})) is result
        # With no video or player, only the journal keeps the call, without its result.
        assert [path.name for path in folder.iterdir()] == [".journal.sqlite3"]
        assert b"do not serialize" not in (folder / ".journal.sqlite3").read_bytes()


def test_missing_mp4_reports_publication_failure_without_losing_the_render_reply(tmp_path):
    async def invoke(name, args):
        return dict(start=0, end=1, total=1, output="missing.mp4")

    result = asyncio.run(observe(Workspace(tmp_path), invoke, "edit_visuals", {"action": "render"}))
    assert result["output"] == "missing.mp4" and "live_error" in result
    assert "live_version" not in result


@pytest.mark.parametrize("hooked", [True, False])
def test_external_revisions_publish_without_required_passes(tmp_path, hooked):
    server = client(tmp_path)
    if hooked:
        assert event(server, "UserPromptSubmit") == {}
    make_movie(tmp_path / "one.mp4")
    make_movie(tmp_path / "two.mp4", (220, 110, 40))
    first = review(server, op="publish", video="one.mp4", why="Track the moving block from 0 to 4s.")
    assert "review_workflow" not in first
    again = review(server, op="publish", video="one.mp4", why="Keep the block visible for all four seconds.")
    assert again["video"] == first["video"]
    second = review(server, op="publish", video="two.mp4", why="Warm up the block at 0s for contrast.")
    assert second["video"] != first["video"]
    assert len(list((tmp_path / "output/live").glob("*.mp4"))) == 2
    caption = review(server, op="publish", video=first["video"], why="The first version uses blue from 0s.")
    assert "review_workflow" not in caption
    assert caption["video"] == first["video"]
    if hooked:
        assert event(server) == {}


def test_worker_completion_snapshots_and_seeks_only_matching_file(tmp_path, active):
    workspace = Workspace(tmp_path)
    source = tmp_path / "test.mp4"
    make_movie(source)
    result = {"start": 0, "end": 1, "total": 1, "output": "test.mp4"}
    for background in (True, False):
        Observation(workspace, "edit_visuals", {"action": "render"}).send("done", result, background=background)
    assert len(list(active.glob("*.mp4"))) == 1
    assert events(active)[0]["render"] == events(active)[1]["render"]

    def send_marker(route, options):
        tool, action = route.split(".")
        Observation(workspace, tool, {"action": action, "options": options}).send("done", {})

    for route, options, at in [
        ("prepare_audio.separate", {"path": "test.mp4", "start": 2.75, "end": 3}, 2.75),
        ("edit_visuals.segment", {"video": "test.mp4", "seed_frame": 48, "box": [32, 18, 128, 72]}, 2),
    ]:
        send_marker(route, options)
        marker = next(active.glob(".agent-*.json"))
        data = json.loads(marker.read_text())
        assert data["seconds"] == at and data["action"] == route
    assert data["point"] == [0.25, 0.25]
    source.write_bytes(b"changed source")
    send_marker(route, options)
    assert "marker" not in events(active)[-1]
    assert json.loads(marker.read_text()) == data
    Observation(workspace, "edit_visuals", {"action": "render"}).send("done", result)
    assert events(active)[-1]["preview_failed"]
    assert len(list(active.glob("*.mp4"))) == 1


def test_native_stdio_live(tmp_path):
    """Follow a real stdio catalog query while a player shows the folder."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import get_default_environment, stdio_client

    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)

    async def exercise():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "clipflow.agent.mcp_server", "--workspace", str(tmp_path)],
            # The client passes on few variables, and outside Windows the settings folder holds the player's lock.
            env={**get_default_environment(), "CLIPFLOW_SETTINGS": os.environ["CLIPFLOW_SETTINGS"]},
        )
        async with stdio_client(params, errlog=log) as streams, ClientSession(*streams) as session:
            await session.initialize()

            result = await session.call_tool(
                "edit_visuals", dict(action="catalog", options=dict(fast=True, images=False, limit=1, intent="flash"))
            )
            assert not result.isError, result.content[0].text
            json.loads(result.content[0].text)


    # The subprocess needs a real file descriptor even under pytest's Python stream capture.
    with live_windows.listener(folder.resolve()), (tmp_path / "server.log").open("w") as log:
        asyncio.run(exercise())
    assert [item["phase"] for item in events(folder)] == ["started", "done"]
    with live_windows.writer(folder) as registered:
        assert not registered


def test_parallel_events_isolated_bounded_and_session_scoped(tmp_path):
    import time
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    workspace = Workspace(tmp_path)
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    earlier = Observation(workspace, "edit_visuals", {"action": "render"})
    (folder / ".session.json").write_text(json.dumps({"started": earlier.started + 0.001, "previous": []}))
    time.sleep(0.005)

    def pair(_):
        item = Observation(workspace, "review_edit", {"options": {"op": "remember"}})
        item.send("started")
        item.send("done", {"state": "failed", "error": "secret"})

    with live_windows.listener(folder):
        earlier.send("done", {"state": "done"})
        assert not (folder / ".activity.json").exists()
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(pair, range(16)))
        log = events(folder)
        assert len(log) == 32
        assert set(Counter(row["call"] for row in log).values()) == {2}
        assert all(row["phase"] in ("started", "failed") for row in log)
        assert "secret" not in json.dumps(log)
        for i in range(18):
            pair(i)
        assert len(events(folder)) == 64
    before = events(folder)
    pair(None)
    assert events(folder) == before


def test_observer_does_not_add_tokens_or_change_failures(active, editor, monkeypatch, tmp_path):
    from mcp.server.fastmcp.exceptions import ToolError

    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("CLIPFLOW_MEMORY", raising=False)

    async def call():
        result = await editor.call_tool("review_edit", dict(action="workflow", options={"op": "remember"}))
        with pytest.raises(ToolError) as exc:
            await editor.call_tool("edit_visuals", {"action": "segment", "options": {"video": "missing.mp4"}})
        return result, str(exc.value)

    enabled = asyncio.run(call())
    monkeypatch.setattr(live_windows, "writer", lambda folder, **kwargs: nullcontext(False))
    assert asyncio.run(call()) == enabled
    assert len(events(active)) == 4


def _mock_player(monkeypatch, launch):
    from clipflow.agent import live_command

    monkeypatch.setattr(live_command, "_opened", {})
    monkeypatch.setattr(live_command, "_offered", set())
    monkeypatch.setattr(live_command, "find_spec", lambda name: object())
    monkeypatch.setattr(live_command, "_screen", lambda env: env)
    monkeypatch.setattr(live_command.processes, "popen", launch)
    monkeypatch.setenv("CLIPFLOW_OPEN_LIVE", "1")


def test_chat_offers_live_once_per_edit_and_opens_the_selected_project_on_request(tmp_path, monkeypatch):
    from mcp.server.fastmcp.exceptions import ToolError

    make_movie(tmp_path / "one.mp4")
    project = tmp_path / "edit"
    project.mkdir()
    started = []
    _mock_player(monkeypatch, lambda command, **o: started.append((command, o)) or SimpleNamespace(poll=lambda: None))
    monkeypatch.delenv("CLIPFLOW_OPEN_LIVE")
    monkeypatch.setenv("CLIPFLOW_LIVE_BACKGROUND", "1")
    server = client(tmp_path)
    first = review(server, op="announce", title="First", live_project=" edit ")
    offer = first["live_offer"]
    assert offer["action"] == "workflow"
    assert offer["options"] == {"op": "open_live", "live_project": "edit"}
    assert "live_offer" not in review(server, op="announce", phrase="Revising", live_project="edit")
    version = review(server, op="publish", video="one.mp4", why="Keep the block visible at 0s.", live_project="edit")
    assert "live_offer" not in version and (tmp_path / version["video"]).is_file()
    second = review(server, op="publish", title="Second", video="one.mp4",
                    why="Reuse the opening at 0s for comparison.", live_project="edit")
    assert second["live_offer"] == offer
    with pytest.raises(ToolError, match="workspace"):
        review(server, op="open_live", live_project="..")
    assert not started
    assert review(server, offer["action"], **offer["options"])["live"] == "Launch requested"
    (command, options), = started
    assert command[-3:] == ["live", "--folder", str(project / "output/live")]
    assert "CLIPFLOW_LIVE_BACKGROUND" not in options["env"]


@pytest.mark.parametrize("mode", ["ask", "manual", "already_open", "unavailable"])
def test_first_render_can_offer_live_without_launching_it(tmp_path, monkeypatch, mode):
    from clipflow.agent import live_command

    make_movie(tmp_path / "one.mp4")
    _mock_player(monkeypatch, lambda *args, **kwargs: pytest.fail("Unexpected launch"))
    monkeypatch.setenv("CLIPFLOW_OPEN_LIVE", "0" if mode == "manual" else "")
    monkeypatch.setattr(live_windows, "player_open", lambda: mode == "already_open")
    if mode == "unavailable":
        monkeypatch.setattr(live_command, "find_spec", lambda name: None)
    server = client(tmp_path)
    respond(monkeypatch, output="one.mp4")
    first = render(server)
    assert (tmp_path / first["live_version"]).is_file()
    assert ("live_offer" in first) == (mode == "ask")
    monkeypatch.setattr(live_windows, "player_open", lambda: False)
    assert "live_offer" not in render(server)


def test_the_first_video_of_an_unnamed_edit_opens_the_player_and_appears_there(tmp_path, monkeypatch):
    started, running = [], SimpleNamespace(poll=lambda: None)
    _mock_player(monkeypatch, lambda command, **o: started.append(command) or running)
    make_movie(tmp_path / "cut.mp4")
    workspace, folder = Workspace(tmp_path), tmp_path / "output/live"

    def finish(route, result):
        Observation(workspace, route, {"action": "render"} if route == "edit_visuals" else {}).send("done", result)

    finish("edit_visuals", {"state": "failed", "error": "No video"})
    finish("prepare_audio", {"state": "done"})
    assert not started and not folder.exists()
    finish("edit_visuals", {"start": 0, "end": 1, "total": 1, "output": "cut.mp4"})
    assert len(started) == 1 and len(list(folder.glob("*.mp4"))) == 1
    assert events(folder)[-1]["render"]
    running.poll = lambda: 0  # The user closed the window.
    finish("edit_visuals", {"start": 0, "end": 1, "total": 1, "output": "cut.mp4"})
    assert len(started) == 1


def test_failed_launch_retries_and_versions_survive_startup_and_close(tmp_path, monkeypatch):
    attempts, running = [], SimpleNamespace(poll=lambda: None)

    def launch(command, **options):
        attempts.append(command)
        if len(attempts) == 1:
            raise OSError("Launch failed")
        return running

    _mock_player(monkeypatch, launch)
    server = client(tmp_path)
    review(server, op="announce", title="Moving block")
    assert len(attempts) == 1
    folder = tmp_path / "output/live"
    for i in range(3):
        name = f"v{i}.mp4"
        make_movie(tmp_path / name, (60, 100 + i * 40, 230))
        if i == 2:
            running.poll = lambda: 0
        with monkeypatch.context() as patch:
            respond(patch, output=name)
            result = render(server)
        assert "review_workflow" not in result
        assert (tmp_path / result["live_version"]).read_bytes() == (tmp_path / name).read_bytes()
        assert len(attempts) == 2 and not live_windows.watched(folder)
    assert len(list(folder.glob("*.mp4"))) == 3
