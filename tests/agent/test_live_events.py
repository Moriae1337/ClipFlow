import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.agent.mcp.live_events import Observation, observe
from clipflow.agent.mcp.workflow import Publish, publish_version
from clipflow.agent.project import deliver
from clipflow.core.workspace import Workspace
from clipflow.live import presence as live_windows
from clipflow.live.edits import edit_format
from clipflow.live.edits.versions import revision_key
from clipflow.live.review import journal
from tests.helpers.compact import client, reply, review
from tests.helpers.evidence import make_movie


@pytest.fixture
def active(tmp_path):
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    return folder


def test_all_tools_report_even_validation_failures(active, editor):
    from mcp.server.fastmcp.exceptions import ToolError

    async def exercise():
        tools = await editor.list_tools()
        assert len(tools) == 4
        for tool in tools:
            with pytest.raises(ToolError):
                await editor.call_tool(tool.name, {"action": "UNKNOWN_ACTION"})
        rows = journal.entries(active)
        assert [row["phase"] for row in rows] == ["failed"] * 4 and all(row["note"] for row in rows)

    asyncio.run(exercise())


def test_external_video_must_match_live_before_publication_or_delivery(tmp_path: Path, active: Path) -> None:
    workspace = Workspace(tmp_path)
    source = tmp_path / "output/work/other.mp4"
    source.parent.mkdir()
    make_movie(source)
    request = Publish(op="publish", video="output/work/other.mp4", why="Follow the block for four seconds.")
    edit_format.record(active, (640, 360))
    with pytest.raises(ValueError, match="Live requires 640"):
        publish_version(workspace, request)
    edit_format.record(active, (320, 180))
    edit_format.choose_rate(active, 60)
    observation = Observation(workspace, "edit_visuals", {"action": "prepare_video"})
    receipt = observation.send("done", reply(output=request.video))
    assert receipt["snapshot"] is None and "Live requires 60 fps" in receipt["live_error"]
    with pytest.raises(ValueError, match="Live requires 60 fps"):
        deliver(workspace, request.video, "final.mp4")
    assert not list(active.glob("*.mp4")) and not (tmp_path / "output/final/final.mp4").exists()
    edit_format.choose_rate(active, 24)
    assert deliver(workspace, request.video, "final.mp4")["video"]["fps"] == 24


def test_repeated_completion_publishes_once_and_links_calls_to_the_matching_file(tmp_path, active):
    workspace = Workspace(tmp_path)
    source = tmp_path / "test.mp4"
    make_movie(source)

    def send(name, result=(), **arguments):
        observation = Observation(workspace, name, arguments)
        observation.send("started")
        return observation.send("done", list(result))

    result = reply(start=0, end=1, total=1, output="test.mp4")
    receipts = [send("edit_visuals", result, action="prepare_video") for _ in range(2)]
    version, = active.glob("*.mp4")
    assert receipts == [{"snapshot": f"output/live/{version.name}"}] * 2
    send("prepare_audio", action="separate", options=dict(path="test.mp4", start=2.75, end=3))
    call = [row for row in journal.entries(active) if row["kind"] == "call"][-1]
    assert (call["version"], call["seconds"]) == (revision_key(version), 2.75)
    source.write_bytes(b"changed source")
    send("edit_visuals", action="segment", options=dict(video="test.mp4", seed_frame=48))
    assert [row for row in journal.entries(active) if row["kind"] == "call"][-1]["version"] is None
    assert send("edit_visuals", result, action="prepare_video") == {"snapshot": None}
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
                "edit_visuals", dict(action="catalog", options=dict(fast=True, images=False, limit=1, intent="blur"))
            )
            assert not result.isError, result.content[0].text
            json.loads(result.content[0].text)


    # The subprocess needs a real file descriptor even under pytest's Python stream capture.
    with live_windows.listener(folder.resolve()), (tmp_path / "server.log").open("w") as log:
        asyncio.run(exercise())
    row, = journal.entries(folder)
    assert row["phase"] == "done"
    assert not live_windows.watched(folder)


def _mock_player(monkeypatch, launch):
    from clipflow.agent import live_launch

    monkeypatch.setattr(live_launch, "_opened", {})
    monkeypatch.setattr(live_launch, "_offered", set())
    monkeypatch.setattr(live_launch, "find_spec", lambda name: object())
    monkeypatch.setattr(live_launch, "_screen", lambda env: env)
    monkeypatch.setattr(live_launch.processes, "popen", launch)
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


def test_the_first_video_of_an_unnamed_edit_opens_the_player_and_appears_there(tmp_path, monkeypatch):
    started, running = [], SimpleNamespace(poll=lambda: None)
    _mock_player(monkeypatch, lambda command, **o: started.append(command) or running)
    make_movie(tmp_path / "cut.mp4")
    workspace, folder = Workspace(tmp_path), tmp_path / "output/live"

    def finish(route, result):
        Observation(workspace, route, {"action": "prepare_video"} if route == "edit_visuals" else {}).send("done", reply(**result))

    finish("edit_visuals", {"state": "failed", "error": "No video"})
    finish("prepare_audio", {"state": "done"})
    assert not started and not folder.exists()
    finish("edit_visuals", {"start": 0, "end": 1, "total": 1, "output": "cut.mp4"})
    assert len(started) == 1 and len(list(folder.glob("*.mp4"))) == 1
    assert next(row for row in journal.entries(folder) if row["kind"] == "version")
    running.poll = lambda: 0  # The user closed the window.
    finish("edit_visuals", {"start": 0, "end": 1, "total": 1, "output": "cut.mp4"})
    assert len(started) == 1


def _live(root):
    folder = root / "output/live"
    folder.mkdir(parents=True)
    return folder


def _call(root, name, result=None, error=None, **arguments):
    async def invoke(name, arguments):
        if error:
            raise error
        return reply(**(result or {"state": "done"}))

    return asyncio.run(observe(Workspace(root), invoke, name, arguments))


def test_calls_are_kept_in_plain_words_without_a_player(tmp_path):
    folder = _live(tmp_path)
    _call(tmp_path, "prepare_audio", action="lines", options=dict(video="media/fight.mp4", start=4, end=6.5))
    _call(tmp_path, "prepare_audio", action="search", options=dict(query="metal impact"))
    for _ in range(3):
        _call(tmp_path, "review_edit", action="workflow", options=dict(op="feedback"))
    _call(tmp_path, "review_edit", action="workflow", options=dict(op="feedback", id="a", reply="Made it darker."))
    with pytest.raises(ValueError):
        _call(tmp_path, "edit_visuals", action="prepare_video", options=dict(video="project.mp4"),
              error=ValueError("Error executing tool edit_visuals: Missing\nsource.mp4"))
    _call(tmp_path, "prepare_audio", {"state": "failed", "error": "No voice"}, options=dict(secret={"private": "text"}))
    rows = journal.entries(folder)
    assert [(row["text"], row["count"], row["phase"], row["note"]) for row in rows] == [
        ("Searched the spoken lines \u00b7 fight.mp4 \u00b7 4.00\u20136.50 s", 1, "done", ""),
        ("Searched for sounds \u00b7 \u201cmetal impact\u201d", 1, "done", ""),
        ("Checked for your notes", 3, "done", ""),
        ("Replied to your note", 1, "done", "Made it darker."),
        ("Prepared video \u00b7 project.mp4", 1, "failed", "Missing source.mp4"),
        ("Separated voice from background", 1, "failed", "No voice"),
    ]
    assert b"private" not in (folder / journal.DB).read_bytes()


def test_many_calls_at_once_are_all_kept_and_every_action_has_words(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from clipflow.agent.mcp.live_events import _DEFAULT
    from clipflow.agent.mcp.routes import ACTIONS

    folder, workspace = _live(tmp_path), Workspace(tmp_path)

    def one(number):
        item = Observation(workspace, "edit_visuals", dict(action="prepare_video", video=f"{number}.mp4"))
        item.send("started")
        item.send("done", reply(state="done"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, range(100)))  # Far past the 64 events the status file holds.
    rows = journal.entries(folder)
    assert len(rows) == 100 and {row["phase"] for row in rows} == {"done"}
    for tool in ACTIONS.keys() | _DEFAULT.keys():
        for action in {*ACTIONS.get(tool, ()), *filter(None, [_DEFAULT.get(tool)])}:
            assert action in journal.WORDS[tool], (tool, action)
