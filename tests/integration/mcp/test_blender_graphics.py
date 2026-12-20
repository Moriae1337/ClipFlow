"""Exercise Blender approval, previews and reusable revisions through MCP."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from clipflow.application.mcp import blender_revisions as revisions
from clipflow.application.mcp.capabilities import get_capabilities
from clipflow.application.mcp.workspace import Workspace
from clipflow.infrastructure.blender_path import blender_path
from clipflow.interfaces.mcp.tools import create_server

pytest.importorskip("mcp")
from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError


@pytest.fixture
def scene(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    src = tmp_path / "input"
    src.mkdir()
    (src / "scene.py").write_bytes(b"original")
    (src / "texture.png").write_bytes(b"texture")
    (src / "private.txt").touch()
    monkeypatch.setenv("CLIPFLOW_BLENDER_EXE", sys.executable)
    monkeypatch.delenv("CLIPFLOW_NODE_EXE", raising=False)
    approvals = []

    async def approve(self, message, schema):
        approvals.append(message)
        return SimpleNamespace(action="accept", data=schema(approve=True))

    monkeypatch.setattr(Context, "elicit", approve)
    args = dict(scene="input", assets=["texture.png"], width=64, height=36, duration_frames=4,
                parameters={"text": "One", "seed": 42})
    return ws, create_server(SimpleNamespace(workspace=ws)), args, approvals


def _call(server, name, **args):
    reply = asyncio.run(server.call_tool(name, args))
    return reply[1] if isinstance(reply, tuple) else json.loads(reply[0].text)


def _final(server, args, **change):
    return _call(server, "render_graphics", engine="blender", source_id="title", fps_num=24, **args, **change)


def test_configuration_and_schema(scene, monkeypatch):
    ws, server, _, _ = scene
    assert blender_path() == Path(sys.executable).resolve()
    status = get_capabilities(ws)["features"]["blender"]
    assert status["configured"] and not status["runtime_verified"] and status["requires_confirmation"]
    monkeypatch.setenv("CLIPFLOW_BLENDER_EXE", "scene.py")
    assert not get_capabilities(ws)["features"]["blender"]["configured"]
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    for name in ("preview_graphics", "render_graphics", "rerender_graphics"):
        tool = tools[name]
        assert tool.annotations.openWorldHint and not tool.annotations.readOnlyHint
        assert {"trusted", "executable", "approved_fingerprint"}.isdisjoint(tool.inputSchema["properties"])
    assert tools["render_graphics"].inputSchema["properties"]["engine"]["default"] == "hyperframes"


def test_bad_inputs_never_request_approval(scene):
    ws, server, args, approvals = scene
    for fields in ({"frames": [0]}, {"frames": [1, 1]}, {"frames": [5]}, {"frames": [1], "scale_percent": 0}):
        with pytest.raises(ToolError):
            _call(server, "preview_graphics", **args, **fields)
    with pytest.raises(ToolError, match="lossless"):
        _final(server, args, profile="prores")
    with pytest.raises(ToolError):
        _final(server, dict(args, assets=["../other"]))
    with pytest.raises(ToolError, match="omit scene.py"):
        _final(server, dict(args, assets=["scene.py"]))
    assert not approvals and not (ws.root / "output").exists()


@pytest.mark.parametrize("action", ["decline", "cancel", "unavailable", "scene.py", "texture.png"])
def test_approval_is_required_and_bound_to_staged_inputs(scene, monkeypatch, action):
    ws, server, args, _ = scene

    async def confirm(self, message, schema):
        if action == "unavailable":
            raise RuntimeError
        if action in ("decline", "cancel"):
            return SimpleNamespace(action=action, data=None)
        (ws.root / "input" / action).write_bytes(b"changed")
        return SimpleNamespace(action="accept", data=schema(approve=True))

    monkeypatch.setattr(Context, "elicit", confirm)
    monkeypatch.setattr(revisions, "render_blender_graphics", lambda **kw: pytest.fail("Unexpected execution"))
    reasons = {"decline": "confirmation_declined", "cancel": "confirmation_cancelled",
               "unavailable": "confirmation_unavailable"}
    if action in reasons:
        expected = {"status": "cancelled", "reason": reasons[action]}
        assert _final(server, args) == expected
        assert _call(server, "preview_graphics", **args) == expected
        assert not (ws.root / "output").exists()
    else:
        with pytest.raises(ToolError, match="inputs changed"):
            _final(server, args)
        assert not list(ws.root.rglob("v001"))


def test_preview_order_and_text_only_client(scene, monkeypatch):
    ws, server, args, approvals = scene

    def preview(*, output_root, frames, scale_percent, **kwargs):
        assert scale_percent == 50 and kwargs["trusted"]
        root = output_root / "preview"
        root.mkdir()
        images = [root / f"frame_{i:06d}.png" for i in frames]
        for path in images:
            Image.new("RGBA", (32, 18), (20, 40, 60, 128)).save(path)
        return SimpleNamespace(directory=root, images=images, frames=frames, width=32, height=18, scale_percent=50)

    monkeypatch.setattr(revisions, "preview_blender_graphics", preview)
    args["frames"] = [4, 1]
    reply = asyncio.run(server.call_tool("preview_graphics", args))
    assert [part.type for part in reply] == ["text", "text", "image", "text", "image"]
    assert json.loads(reply[0].text)["inline_frames"] == [4, 1]
    result = _call(server, "preview_graphics", **args, include_images=False)
    assert result["inline_frames"] == [] and result["frames"] == [4, 1]
    assert all((ws.root / path).is_file() for path in result["images"])
    assert "Python" in approvals[0] and not list(ws.root.rglob("*.graphics.json"))


@pytest.mark.parametrize("granted", [True, False])
@pytest.mark.parametrize("transparent", [True, False])
def test_blender_revision_replays_saved_sources(scene, monkeypatch, transparent, granted):
    ws, server, args, approvals = scene
    if granted:
        from clipflow.application.mcp.graphics_revisions import scene_hashes
        from clipflow.application.mcp.scene_trust import scene_grant

        files = scene_hashes(ws, "input", ("texture.png",), "scene.py")
        grant = scene_grant("scene.py", files, args["parameters"], {"text": "text"})
        monkeypatch.setenv("CLIPFLOW_TRUSTED_SCENES", json.dumps([grant]))
        server = create_server(SimpleNamespace(workspace=ws))

    def render(*, script, parameters, output_root, require_transparency, **kwargs):
        assert script.read_bytes() == b"original"
        assert not (script.parent / "private.txt").exists()
        assert (script.parent / "texture.png").read_bytes() == b"texture"
        assert require_transparency == transparent
        work = output_root / "generated"
        work.mkdir()
        movie = work / "render.mov"
        movie.write_bytes(parameters.read_bytes())
        blend = work / "scene.blend"
        blend.write_bytes(b"editable")
        return SimpleNamespace(directory=work, scene=blend, movie=movie, transparent=transparent)

    def probe(executable, path):
        assert path.read_bytes() == b"editable"
        return dict(camera="Main", camera_type="CAMERA", frame_start=1, frame_end=4, frame_step=1,
                    width=64, height=36, fps=24, fps_base=1, engine_version="5.1.2", assets=[], absolute_assets=[])

    monkeypatch.setattr(revisions, "render_blender_graphics", render)
    monkeypatch.setattr(revisions, "probe_blender_scene", probe)
    first = _final(server, args, require_transparency=transparent)
    (ws.root / "input/scene.py").write_bytes(b"changed")
    assert (ws.root / first["blend"]).is_file()
    second = _call(server, "rerender_graphics", media=first["media"], parameters={"text": "Two"})
    assert first["media"] != second["media"] and second["revision"] == 2
    for item, text in [(first, "One"), (second, "Two")]:
        meta = _call(server, "inspect_graphics_source", media=item["media"])["source"]
        assert meta["engine"] == "blender" and meta["engine_version"] == "5.1.2"
        assert meta["parameters"] == {"text": text, "seed": 42}
        assert meta["alpha_mode"] == ("straight" if transparent else "opaque")
        assert "render/scene.blend" in meta["assets"]
    with pytest.raises(ToolError, match="Unknown graphics parameters"):
        _call(server, "rerender_graphics", media=first["media"], parameters={"oops": 1})
    if granted:
        assert not approvals
    else:
        assert len(approvals) == 2 and approvals[0] != approvals[1]

    def preview(*, parameters, script, output_root, frames, scale_percent, **kwargs):
        assert json.loads(parameters.read_bytes()) == {"text": "Draft", "seed": 42}
        assert script.read_bytes() == b"original"
        images = [output_root / f"frame_{i:06d}.png" for i in frames]
        for path in images:
            Image.new("RGBA", (32, 18), (255, 0, 0, 128)).save(path)
        return SimpleNamespace(directory=output_root, images=images, frames=frames, width=32, height=18,
                               scale_percent=scale_percent)

    monkeypatch.setattr(revisions, "preview_blender_graphics", preview)
    saved = {"media": first["media"], "parameters": {"text": "Draft"}}
    draft = _call(server, "preview_graphics", **saved)
    assert draft["frames"] == [1, 2, 4]
    assert len(approvals) == (0 if granted else 3)
    assert len(list(ws.root.rglob("*.graphics.json"))) == 2
    with pytest.raises(ToolError, match="inherit"):
        _call(server, "preview_graphics", **saved, width=128)
    with pytest.raises(ToolError, match="Choose"):
        _call(server, "preview_graphics", **saved, scene="input")


def test_preview_cancellation_prevents_publication(scene, monkeypatch):
    ws, _, args, _ = scene
    request = dict(args, assets=tuple(args["assets"]), frames=(2,), scale_percent=50, require_transparency=False)

    def preview(*, output_root, **kwargs):
        path = output_root / "frame_000002.png"
        path.write_bytes(b"preview")
        return SimpleNamespace(images=[path])

    def cancel(count):
        assert count == 1
        raise asyncio.CancelledError

    monkeypatch.setattr(revisions, "preview_blender_graphics", preview)
    with pytest.raises(asyncio.CancelledError):
        revisions.run_blender_revision(
            ws, blender_path(), request, approved_fingerprint=revisions.blender_fingerprint(ws, request),
            trusted=True, progress=cancel,
        )
    assert not list(ws.root.rglob("frame_*.png"))


def test_reject_scene_with_absolute_links_to_temporary_files(scene, monkeypatch):
    ws, server, args, _ = scene

    def render(*, output_root, **kwargs):
        work = output_root / "generated"
        work.mkdir()
        (work / "scene.blend").write_bytes(b"scene")
        (work / "render.mov").write_bytes(b"movie")
        return SimpleNamespace(directory=work, scene=work / "scene.blend", movie=work / "render.mov")

    def probe(executable, path):
        texture = str(path.parent.parent / "scene/texture.png")
        return dict(camera="Main", camera_type="CAMERA", frame_start=1, frame_end=4, frame_step=1,
                    width=64, height=36, fps=24, fps_base=1, engine_version="5.1.2",
                    assets=[texture], absolute_assets=[texture])

    monkeypatch.setattr(revisions, "render_blender_graphics", render)
    monkeypatch.setattr(revisions, "probe_blender_scene", probe)
    with pytest.raises(ToolError, match="Pack temporary"):
        _final(server, args)
    assert not list(ws.root.rglob("v001"))
