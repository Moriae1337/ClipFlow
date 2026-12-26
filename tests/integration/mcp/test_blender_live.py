"""Exercise approval scope, worker reuse, durable edits and draft timing."""

import asyncio
import json
import os
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from clipflow.agent.blender_command import handle_blender
from clipflow.cli import main
from clipflow.core import graphics_trust
from clipflow.core.workspace import Workspace
from clipflow.picture.blender import session as live
from clipflow.picture.blender.scenes import prepare_scene, scene_fingerprint
from tests.helpers.operations_server import create_server

pytest.importorskip("mcp")
from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError


def report():
    return dict(camera="Camera", warnings=[], fps=24, fps_base=1, width=1280, height=720,
                frame_start=1, frame_end=240, transparent_film=False, suggested_frames=[1, 240])


def test_draft_sampling_preserves_clock():
    grid, rate = live.sample_plan(report(), live.LiveStep(action="draft"))
    assert rate == 12 and grid == dict(width=854, height=480, frames=list(range(1, 241, 2)))
    scene = dict(report(), fps=30, fps_base=1.0010000467300415)
    grid, rate = live.sample_plan(scene, live.LiveStep(action="draft", frame=10, end_frame=46))
    assert len(grid["frames"]) == len(set(grid["frames"])) == 15
    assert grid["frames"][0] == 10 and grid["frames"][-1] <= 46
    assert len(grid["frames"]) / rate == Fraction(37 * 1001, 30000)
    for settings in (dict(end_frame=241), dict(frame=7, end_frame=6)):
        with pytest.raises(ValueError):
            live.sample_plan(report(), live.LiveStep(action="draft", **settings))
    with pytest.raises(ValueError, match="360"):
        live.sample_plan(dict(report(), frame_end=1000), live.LiveStep(action="draft"))


def test_review_reports_source_frames_without_rejecting_holds(tmp_path):
    for i, color in enumerate(["black", "black", (0, 0, 0, 0), "white"]):
        Image.new("RGBA", (12, 8), color).save(tmp_path / f"{i:06d}.png")
    assert live.verify_samples(tmp_path, [5, 7, 9, 11], 12, 8) == {
        "transparent": [9], "black": [5, 7], "same_as_previous": [7],
    }
    with pytest.raises(ValueError, match="Missing"):
        live.verify_samples(tmp_path, list(range(1, 6)), 12, 8)


@pytest.mark.parametrize("options", [
        {"action": "frame"},
        {"action": "frame", "frame": 1, "end_frame": 2},
    ])
def test_no_arbitrary_commands(options):
    with pytest.raises(ValidationError):
        live.LiveStep(**options)


@pytest.fixture
def setup(tmp_path, tmp_path_factory, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path_factory.mktemp("profile") / "settings.json"))
    ws = Workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLIPFLOW_BLENDER_EXE", sys.executable)
    (tmp_path / "source.blend").write_bytes(b"original")
    workers = []

    class Worker:
        def __init__(self, executable, blend):
            workers.append(self)
            self.closed = False
            self.calls = []

        def call(self, command, **options):
            self.calls.append(command["action"])
            if "save" in command:
                Path(command["save"]).write_bytes(b"edited")
            if "folder" in command:
                for i in range(len(command["frames"])):
                    Image.new("RGBA", (command["width"], command["height"])).save(
                        Path(command["folder"]) / f"{i:06d}.png"
                    )
            return report()

        def close(self):
            self.closed = True

    monkeypatch.setattr(live, "BlenderWorker", Worker)
    return ws, workers


def client(ws, monkeypatch, decisions):
    server = create_server(SimpleNamespace(workspace=ws))

    async def answer(self, message, schema):
        assert "10 minutes" in message
        return SimpleNamespace(action=decisions.pop(0), data=schema(approve=True))

    monkeypatch.setattr(Context, "elicit", answer)

    def call(name, **args):
        result = asyncio.run(server.call_tool(name, args))
        return result[1] if isinstance(result, tuple) else json.loads(result[0].text)

    return call


def test_mcp_approval_reuse_and_close(setup, monkeypatch):
    ws, workers = setup
    call = client(ws, monkeypatch, ["cancel", "accept"])
    assert call("open_blender_session", blend="source.blend")["reason"] == "confirmation_cancelled"
    assert not workers
    sid = call("open_blender_session", blend="source.blend")["session_id"]
    with pytest.raises(ToolError, match="expired"):
        call("blender_session_step", session_id="other", step={"action": "inspect"})
    edit = call("blender_session_step", session_id=sid, step={
        "action": "edit", "changes": [{"object": "Camera", "lens_mm": 48}],
    })
    assert (ws.root / edit["blend"]).read_bytes() == b"edited"
    assert edit["render_args"]["width"] == 1280
    image = call("blender_session_step", session_id=sid, step={"action": "frame", "frame": 5})
    assert (ws.root / image["media"]).is_file()
    assert call("close_blender_session", session_id=sid)["status"] == "closed"
    assert len(workers) == 1 and workers[0].closed and workers[0].calls == ["open", "edit", "frame"]
    assert (ws.root / "source.blend").read_bytes() == b"original"
    with pytest.raises(ToolError, match="expired"):
        call("blender_session_step", session_id=sid, step={"action": "inspect"})


def test_revoke_stops_trusted_session_before_next_command(setup, monkeypatch):
    ws, workers = setup
    call = client(ws, monkeypatch, ["cancel"])
    graphics_trust.allow()
    sid = call("open_blender_session", blend="source.blend")["session_id"]
    call("blender_session_step", session_id=sid, step={"action": "inspect"})
    graphics_trust.revoke()
    with pytest.raises(ToolError, match="Graphics trust is off"):
        call("blender_session_step", session_id=sid, step={"action": "inspect"})
    assert workers[0].closed and workers[0].calls == ["open", "inspect"]
    assert call("open_blender_session", blend="source.blend")["reason"] == "confirmation_cancelled"


def test_drift_timeout_and_expiry(setup, monkeypatch):
    ws, workers = setup
    session = live.LiveSession(ws)
    request = prepare_scene(ws, blend="source.blend")
    digest = scene_fingerprint(ws, request)
    with pytest.raises(PermissionError):
        session.open(request, "")
    assert not workers
    sid = session.open(request, digest)["session_id"]
    with pytest.raises(ValueError, match="Close"):
        session.open(request, digest)
    (ws.root / "source.blend").write_bytes(b"changed")
    with pytest.raises(PermissionError):
        session.run(sid, live.LiveStep(action="inspect"))
    assert workers[0].closed and workers[0].calls == ["open"]
    digest = scene_fingerprint(ws, request)
    sid = session.open(request, digest)["session_id"]

    def fail(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(workers[-1], "call", fail)
    with pytest.raises(TimeoutError):
        session.run(sid, live.LiveStep(action="inspect"))
    assert workers[-1].closed
    monkeypatch.setattr(live, "IDLE_SECONDS", 0.05)
    session.open(request, digest)
    session.timer.join(2)
    assert workers[-1].closed and session.session_id is None


def test_cli_live_respects_explicit_digest_under_profile_trust(setup):
    ws, workers = setup
    path = ws.root / "batch.json"
    path.write_text(json.dumps(dict(blend="source.blend", steps=[dict(action="inspect")])))
    args = SimpleNamespace(action="live", request=path, approve_sha256="0" * 64)
    graphics_trust.allow()
    assert handle_blender(args) == 2 and not workers
    args.approve_sha256 = None
    assert handle_blender(args) == 0
    assert workers[0].calls == ["open", "inspect"] and workers[0].closed
    graphics_trust.revoke()
    assert handle_blender(args) == 2 and len(workers) == 1


def test_cli_binds_operations(setup, capsys, monkeypatch):
    monkeypatch.setattr("clipflow.cli.api_keys.apply", lambda: None)
    ws, workers = setup
    path = ws.root / "batch.json"
    request = dict(blend="source.blend", steps=[dict(action="inspect")])
    path.write_text(json.dumps(request))
    args = ["blender", "live", "--request", path.name]
    assert main(args) == 2
    digest = json.loads(capsys.readouterr().out)["sha256"]
    request["steps"].append(dict(action="frame", frame=2))
    path.write_text(json.dumps(request))
    assert main(args + ["--approve-sha256", digest]) == 2
    assert not workers
    digest = json.loads(capsys.readouterr().out)["sha256"]
    assert main(args + ["--approve-sha256", digest]) == 0
    assert workers[0].calls == ["open", "inspect", "frame"] and workers[0].closed


@pytest.mark.skipif(not os.getenv("CLIPFLOW_LIVE_TEST_BLEND"), reason="Requires an explicitly trusted local scene")
def test_real_mcp_live_session(monkeypatch):
    ws = Workspace(Path.cwd())
    call = client(ws, monkeypatch, ["accept"])
    opened = call("open_blender_session", blend=os.environ["CLIPFLOW_LIVE_TEST_BLEND"])
    sid = opened["session_id"]
    try:
        camera = opened["inspection"]["camera"]
        result = call("blender_session_step", session_id=sid, step={
            "action": "edit", "changes": [{"object": camera, "lens_mm": 41}],
        })
        assert (ws.root / result["blend"]).is_file()
        draft = call("blender_session_step", session_id=sid, step={
            "action": "draft", "height": 180, "frame": 1, "end_frame": 8, "fps": 12,
        })
        assert (ws.root / draft["media"]).is_file()
        after = call("blender_session_step", session_id=sid, step={"action": "inspect", "object_type": "CAMERA"})
        assert after["inspection"]["width"] == opened["inspection"]["width"]
        assert any(obj["name"] == camera and obj["lens_mm"] == 41 for obj in after["inspection"]["objects"])
    finally:
        call("close_blender_session", session_id=sid)
