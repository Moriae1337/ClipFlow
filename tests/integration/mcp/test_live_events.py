"""Verify the compact dispatch observer and native preview using real editor calls."""

import asyncio
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from clipflow.agent.mcp.live_events import Observation, observe
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.live import activity as live_windows


@pytest.fixture
def active(tmp_path, monkeypatch):
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    monkeypatch.setattr(live_windows, "writer", lambda folder, **kwargs: nullcontext(True))
    return folder


def events(folder):
    return json.loads((folder / ".activity.json").read_text())


def test_all_tools_report_even_validation_failures(tmp_path, active):
    from mcp.server.fastmcp.exceptions import ToolError

    server = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))

    async def exercise():
        tools = await server.list_tools()
        assert len(tools) == 15
        for tool in tools:
            if tool.name == "project_context":
                args = {"guide_for": "compose_layers"}
                reply = await server.call_tool(tool.name, args)
                assert json.loads(reply[0].text)["group"] == "compose_layers"
            else:
                with pytest.raises(ToolError):
                    await server.call_tool(tool.name, {"action": "PRIVATE_ARGUMENT"})
            start, end = events(active)[-2:]
            assert start["route"].split(".")[0] == tool.name
            assert start["call"] == end["call"]
            assert start["phase"] == "started"
            assert end["phase"] == ("done" if tool.name == "project_context" else "failed")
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
            observe(Workspace(tmp_path), pending, "inspect_scene", {"video": "private.mp4"})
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
        assert asyncio.run(observe(workspace, invoke, "preview_edit", {})) is result
        # With no video or player, only the journal keeps the call, without its result.
        assert [path.name for path in folder.iterdir()] == [".journal.sqlite3"]
        assert b"do not serialize" not in (folder / ".journal.sqlite3").read_bytes()


def test_missing_mp4_reports_publication_failure_without_losing_the_render_reply(tmp_path):
    async def invoke(name, args):
        return dict(state="done", preview="missing.mp4")

    result = asyncio.run(observe(Workspace(tmp_path), invoke, "preview_edit", {}))
    assert result["preview"] == "missing.mp4" and "live_error" in result
    assert "live_version" not in result


def make_movie(path, color=(60, 180, 230)):
    import av
    import numpy as np

    with av.open(str(path), "w") as stream:
        track = stream.add_stream("libx264", rate=24)
        track.width, track.height = 320, 180
        for i in range(96):
            image = np.zeros((180, 320, 3), np.uint8)
            image[60:110, i * 2 : i * 2 + 50] = color
            stream.mux(track.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        stream.mux(track.encode())


@pytest.mark.parametrize("hooked", [True, False])
def test_external_edit_from_publication_through_selection_and_review(tmp_path, hooked):
    from mcp.server.fastmcp.exceptions import ToolError

    from tests.integration.mcp.test_codex_workflow import call, client, frames, key

    server = client(tmp_path)
    run = key(server) if hooked else None
    make_movie(tmp_path / "one.mp4")
    make_movie(tmp_path / "two.mp4", (220, 110, 40))
    first = call(server, op="publish", video="one.mp4", why="Track the moving block from 0 to 4s.")
    review = first["review_workflow"]
    assert review["baseline"] == "one.mp4" and review["stage"] == "refine"
    assert not hooked or review["run"] == run
    again = call(server, op="publish", video="one.mp4", why="Keep the block visible for all four seconds.")
    assert again["video"] == first["video"]
    frames(server, "one.mp4")
    second = call(server, op="publish", video="two.mp4", why="Warm up the block at 0s for contrast.")
    assert second["review_workflow"]["baseline"] == "one.mp4"
    assert second["review_workflow"]["candidate"] == "two.mp4"
    assert len(list((tmp_path / "output/live").glob("*.mp4"))) == 2
    caption = call(server, op="publish", video=first["video"], why="The first version uses blue from 0s.")
    assert "review_workflow" not in caption
    trial = call(server, "compare", baseline="one.mp4", candidate="two.mp4",
                 focus="color", intent="Check contrast", timestamps=[0.125, 0.25])
    chosen = call(server, op="advance", stage="refine", outcome="compared", comparison=trial["comparison"],
                  choice="candidate", observation="Orange stands out better against black.")
    assert chosen["baseline"] == "two.mp4" and chosen["stage"] == "review"
    assert chosen["history"][-1]["decision"]["choice"] == "candidate"
    final = dict(op="advance", stage="review", outcome="verified", observation="Motion reads clearly.")
    with pytest.raises(ToolError, match="frames"):
        call(server, **final)
    frames(server, "two.mp4")
    done = call(server, **final)
    assert done["status"] == "complete"
    report = done["report"]
    assert report["file"] == "two.mp4" and report["comparisons"] == 1
    assert report["frames_sampled"] > 0 and report["audio_windows_sampled"] == 0
    assert "No audio sample" in report["guidance"]


def test_worker_completion_snapshots_and_seeks_only_matching_file(tmp_path, active):
    workspace = Workspace(tmp_path)
    source = tmp_path / "test.mp4"
    make_movie(source)
    result = {"state": "done", "preview": "test.mp4"}
    Observation(workspace, "preview_edit", {}).completed(result)
    Observation(workspace, "preview_edit", {}).send("done", result)
    assert len(list(active.glob("*.mp4"))) == 1
    assert events(active)[0]["render"] == events(active)[1]["render"]
    for route, options, at in [
        ("review_edit.listen", {"path": "test.mp4", "start": 1, "end": 2}, 1),
        ("compose_layers.color", {"video": "test.mp4", "timestamps": [1.25, 2.75]}, 2.75),
        ("compose_layers.segment", {"video": "test.mp4", "seed_frame": 48, "box": [32, 18, 128, 72]}, 2),
    ]:
        Observation(workspace, route.split(".")[0], {"action": route.split(".")[1], "options": options}).send(
            "done", {}
        )
        marker = next(active.glob(".agent-*.json"))
        data = json.loads(marker.read_text())
        assert data["seconds"] == at and data["action"] == route
    assert data["point"] == [0.25, 0.25]
    source.write_bytes(b"changed source")
    Observation(workspace, route.split(".")[0], {"action": route.split(".")[1], "options": options}).send(
        "done", {}
    )
    assert "marker" not in events(active)[-1]
    assert json.loads(marker.read_text()) == data
    Observation(workspace, "preview_edit", {}).send("done", result)
    assert events(active)[-1]["preview_failed"]
    assert len(list(active.glob("*.mp4"))) == 1


def test_native_stdio_live(tmp_path):
    """Follow a real stdio timeline export and frame inspection while a player shows the folder."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    make_movie(tmp_path / "cut.mp4")
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)

    async def exercise():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "clipflow.agent.mcp_server", "--workspace", str(tmp_path)],
        )
        async with stdio_client(params, errlog=log) as streams, ClientSession(*streams) as session:
            await session.initialize()

            async def call(name, **args):
                result = await session.call_tool(name, args)
                assert not result.isError, result.content[0].text
                return json.loads(result.content[0].text)

            guide = await call("project_context", guide_for="compose_layers")
            plan = await call("compose_layers", **guide["vfx"]["example"])
            render = await call(
                "export_edit",
                action="timeline",
                options={
                    "composition": plan["composition"],
                    "include_audio": False,
                    "profile": "mp4",
                },
            )
            await call(
                "compose_layers",
                action="preview",
                options={
                    "composition": plan["composition"],
                    "start_frame": 0,
                    "duration_frames": 36,
                },
            )
            await call(
                "review_edit", action="frames", options={"video": render["video"], "timestamps": [1, 2.5]}
            )

    # The subprocess needs a real file descriptor even under pytest's Python stream capture.
    with live_windows.listener(folder.resolve()), (tmp_path / "server.log").open("w") as log:
        asyncio.run(exercise())
    assert [item["phase"] for item in events(folder)] == ["started", "done"] * 5
    assert events(folder)[-1]["marker"] == events(folder)[-5]["render"]
    assert events(folder)[-3]["render"] != events(folder)[-5]["render"]
    with live_windows.writer(folder) as registered:
        assert not registered


def test_preview_worker_publishes_without_a_second_call(tmp_path, active, monkeypatch):
    from threading import Event

    from clipflow.agent.jobs import EditJobs
    from clipflow.agent.mcp import live_events
    from clipflow.editing.cut import agent_cut

    plan = tmp_path / "trial.edit_plan.json"
    plan.write_text("{}")
    plan.with_name("trial.seen.json").write_text('{"problems": []}')
    release, finished = Event(), Event()
    original = live_events.write_json_atomic

    def record(path, value):
        original(path, value)
        if value[-1]["background"]:
            finished.set()

    def render(*args, output_dir, **kwargs):
        assert release.wait(10)
        video = output_dir / "cut.mp4"
        make_movie(video)
        return {"preview": str(video), "plan": str(plan)}

    monkeypatch.setattr(live_events, "write_json_atomic", record)
    monkeypatch.setattr(agent_cut, "apply_cut", render)
    jobs = EditJobs(Workspace(tmp_path))
    try:
        server = create_server(jobs)
        reply = asyncio.run(server.call_tool("preview_edit", {"plan": str(plan)}))
        assert json.loads(reply[0].text)["state"] == "rendering"
        assert not list(active.glob("*.mp4"))
        release.set()
        assert finished.wait(10)
        log = events(active)
        assert [row["phase"] for row in log] == ["started", "rendering", "done"]
        assert len({row["call"] for row in log}) == 1
        assert log[-1]["render"] and len(list(active.glob("*.mp4"))) == 1
    finally:
        release.set()
        jobs.close()


def test_parallel_events_isolated_bounded_and_session_scoped(tmp_path):
    import time
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    workspace = Workspace(tmp_path)
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    earlier = Observation(workspace, "preview_edit", {})
    (folder / ".session.json").write_text(json.dumps({"started": earlier.started + 0.001, "previous": []}))
    time.sleep(0.005)

    def pair(_):
        item = Observation(workspace, "review_edit", {"action": "measure"})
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


def test_observer_does_not_add_tokens_or_change_failures(tmp_path, active, monkeypatch):
    from mcp.server.fastmcp.exceptions import ToolError

    server = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))

    async def call():
        result = await server.call_tool("project_context", {"guide_for": "compose_layers"})
        with pytest.raises(ToolError) as exc:
            await server.call_tool("review_edit", {"action": "frames", "options": {"video": "missing.mp4"}})
        return result, str(exc.value)

    enabled = asyncio.run(call())
    monkeypatch.setattr(live_windows, "writer", lambda folder, **kwargs: nullcontext(False))
    assert asyncio.run(call()) == enabled
    assert len(events(active)) == 4


def test_the_first_video_of_an_unnamed_edit_opens_the_player_and_appears_there(tmp_path, monkeypatch):
    from clipflow.agent import live_command

    started, running = [], SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(live_command, "_opened", {})
    monkeypatch.setattr(live_command, "_offered", set())
    monkeypatch.setattr(live_command, "find_spec", lambda name: object())
    monkeypatch.setattr(live_command, "_screen", lambda env: env)
    monkeypatch.setattr(live_command.processes, "popen", lambda command, **o: started.append(command) or running)
    monkeypatch.delenv("CLIPFLOW_OPEN_LIVE")
    make_movie(tmp_path / "cut.mp4")
    workspace, folder = Workspace(tmp_path), tmp_path / "output/live"

    def finish(route, result):
        Observation(workspace, route, {}).send("done", result)

    finish("preview_edit", {"state": "failed", "error": "No video"})
    finish("inspect_music", {"state": "done"})
    assert not started and not folder.exists()
    finish("preview_edit", {"state": "done", "preview": "cut.mp4"})
    assert len(started) == 1 and len(list(folder.glob("*.mp4"))) == 1
    assert events(folder)[-1]["render"]
    running.poll = lambda: 0  # The user closed the window.
    finish("preview_edit", {"state": "done", "preview": "cut.mp4"})
    assert len(started) == 1


def test_failed_launch_retries_and_versions_survive_startup_and_close(tmp_path, monkeypatch):
    from clipflow.agent import live_command
    from tests.integration.mcp.test_codex_workflow import call, client, render, respond

    attempts, running = [], SimpleNamespace(poll=lambda: None)

    def launch(command, **options):
        attempts.append(command)
        if len(attempts) == 1:
            raise OSError("Launch failed")
        return running

    monkeypatch.setattr(live_command, "_opened", {})
    monkeypatch.setattr(live_command, "_offered", set())
    monkeypatch.setattr(live_command, "find_spec", lambda name: object())
    monkeypatch.setattr(live_command, "_screen", lambda env: env)
    monkeypatch.setattr(live_command.processes, "popen", launch)
    monkeypatch.delenv("CLIPFLOW_OPEN_LIVE")
    server = client(tmp_path)
    call(server, op="announce", title="Moving block")
    assert len(attempts) == 1
    folder = tmp_path / "output/live"
    for i in range(3):
        name = f"v{i}.mp4"
        make_movie(tmp_path / name, (60, 100 + i * 40, 230))
        if i == 2:
            running.poll = lambda: 0
        with monkeypatch.context() as patch:
            respond(patch, video=name)
            result = render(server)
        assert result["review_workflow"]["stage"] == "refine"
        assert (tmp_path / result["live_version"]).read_bytes() == (tmp_path / name).read_bytes()
        assert len(attempts) == 2 and not live_windows.watched(folder)
    assert len(list(folder.glob("*.mp4"))) == 3
