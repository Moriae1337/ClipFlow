"""Check native scene boundaries, preview selection and opt-in render reuse."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from clipflow.core import graphics_trust
from clipflow.core.workspace import Workspace
from clipflow.picture.blender import blender_revisions as blender_revisions
from clipflow.picture.blender import scenes as blender_scenes
from clipflow.picture.blender.blender_revisions import BlenderRenderCache
from clipflow.picture.blender.scene_runtime import _suggest
from clipflow.picture.blender.scenes import BlenderAsset, BlenderChange, prepare_scene
from tests.helpers.operations_server import create_server

pytest.importorskip("mcp")
from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError


@pytest.fixture
def workspace(tmp_path, tmp_path_factory, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path_factory.mktemp("profile") / "settings.json"))
    monkeypatch.setenv("CLIPFLOW_BLENDER_EXE", sys.executable)
    (tmp_path / "manual.blend").write_bytes(b"original")
    (tmp_path / "box.obj").write_bytes(b"model")
    ws = Workspace(tmp_path)
    server = create_server(SimpleNamespace(workspace=ws))
    confirmations = []

    async def confirm(self, message, schema):
        confirmations.append(message)
        return SimpleNamespace(action="accept", data=schema(approve=True))

    monkeypatch.setattr(Context, "elicit", confirm)

    def call(name, **kwargs):
        result = asyncio.run(server.call_tool(name, kwargs))
        return result[1] if isinstance(result, tuple) else json.loads(result[0].text)

    return ws, call, confirmations


@pytest.mark.parametrize("trusted", [False, True])
def test_inspection_filter_and_editable_copy(workspace, monkeypatch, trusted):
    ws, call, messages = workspace
    if trusted:
        graphics_trust.allow()
    requests = []

    def operate(exe, request):
        requests.append(request)
        if "save" in request:
            Path(request["save"]).write_bytes(b"new")
        return dict(
            fps=30,
            fps_base=1.0010000467300415,
            frame_end=10,
            warnings=[],
            width=1920,
            height=1080,
            transparent_film=True,
            suggested_frames=[1, 7, 10],
        )

    monkeypatch.setattr(blender_scenes, "run_scene_operation", operate)
    call("inspect_blender_scene", blend="manual.blend", object_type="LIGHT", query="Key", offset=4, limit=5)
    assert requests[0]["query"] == "Key" and requests[0]["limit"] == 5 and "save" not in requests[0]
    assert not (ws.root / "output").exists()
    result = call(
        "edit_blender_scene",
        blend="manual.blend",
        changes=[{"object": "Title", "extrusion": 0.2}],
        imports=[{"kind": "model", "path": "box.obj"}],
    )
    assert (ws.root / result["blend"]).read_bytes() == b"new"
    assert (ws.root / "manual.blend").read_bytes() == b"original"
    assert result["preview_args"]["frames"] == [1, 7, 10]
    assert (result["render_args"]["fps_num"], result["render_args"]["fps_den"]) == (30000, 1001)
    assert (ws.root / result["render_args"]["scene"] / "scene.py").is_file()
    assert len(messages) == (0 if trusted else 2) and all("SHA-256" in msg for msg in messages)


@pytest.mark.parametrize(
    "opts",
    [
        {"limit": 33},
        {"layer_id": "title"},
    ],
)
def test_invalid_inspection_rejected_before_confirmation(workspace, opts):
    _, call, messages = workspace
    with pytest.raises(ToolError):
        call("inspect_blender_scene", blend="manual.blend", **opts)
    assert not messages


def test_native_scope_and_confirmation(workspace, monkeypatch):
    ws, call, _ = workspace
    with pytest.raises(ValueError):
        prepare_scene(ws, blend="../outside.blend")
    with pytest.raises(ValueError):
        prepare_scene(ws, blend="box.obj")
    with pytest.raises(ValueError):
        prepare_scene(ws, blend="manual.blend", changes=[], imports=[])
    with pytest.raises(ValueError):
        prepare_scene(ws, blend="manual.blend", imports=[BlenderAsset(kind="model", path="../other.obj")])
    monkeypatch.setattr(blender_scenes, "run_scene_operation", lambda *a: pytest.fail("Unapproved Blender"))

    async def deny(self, message, schema):
        return SimpleNamespace(action="decline", data=None)

    monkeypatch.setattr(Context, "elicit", deny)
    assert call("inspect_blender_scene", blend="manual.blend") == {
        "status": "cancelled", "reason": "confirmation_declined",
    }

    async def mutate(self, message, schema):
        (ws.root / "box.obj").write_bytes(b"other")
        return SimpleNamespace(action="accept", data=schema(approve=True))

    monkeypatch.setattr(Context, "elicit", mutate)
    with pytest.raises(ToolError, match="changed"):
        call("edit_blender_scene", blend="manual.blend", imports=[{"kind": "model", "path": "box.obj"}])
    assert not (ws.root / "output").exists()


@pytest.mark.parametrize(
    "change",
    [{"color": [0, 0, 2]}],
)
def test_invalid_changes(change):
    with pytest.raises(ValidationError):
        BlenderChange(object="A", **change)


def test_asset_formats():
    with pytest.raises(ValidationError):
        BlenderAsset(kind="model", path="code.py")
    with pytest.raises(ValidationError):
        BlenderAsset(kind="texture", path="a.png")
    with pytest.raises(ValidationError):
        BlenderAsset(kind="environment", path="a.hdr", object="camera")


def test_markers_and_action_windows():
    scene = SimpleNamespace(
        frame_start=1,
        frame_end=120,
        timeline_markers=[SimpleNamespace(frame=70)],
        objects=[
            SimpleNamespace(
                data=None, animation_data=SimpleNamespace(action=SimpleNamespace(frame_range=(17, 87)))
            )
        ],
    )
    assert _suggest(scene) == [1, 17, 52, 70, 87, 120]
    scene.timeline_markers = [SimpleNamespace(frame=i) for i in range(500)]
    hints = _suggest(scene)
    assert hints[0] == 1 and hints[-1] == 120 and len(hints) <= 16


def test_preview_cache_invalidation_and_order(workspace, monkeypatch):
    ws, call, messages = workspace
    scene = ws.root / "scene"
    scene.mkdir()
    script = scene / "scene.py"
    script.write_bytes(b"input")
    asset = scene / "asset.png"
    asset.write_bytes(b"asset")
    calls = []

    def render(*, output_root, frames, scale_percent, **kw):
        calls.append(frames)
        paths = [output_root / f"frame_{i:06d}.png" for i in frames]
        for p in paths:
            Image.new("RGB", (32, 18)).save(p)
        (output_root / "scene.blend").write_bytes(b"packed")
        return SimpleNamespace(directory=output_root, images=paths, frames=frames, width=32, height=18,
                               scale_percent=scale_percent)

    monkeypatch.setattr(blender_revisions, "preview_blender_graphics", render)
    args = dict(scene="scene", width=64, height=36, duration_frames=10, assets=["asset.png"], use_cache=True)

    def preview(**overrides):
        return call("preview_graphics", **{**args, **overrides})

    first = preview()
    assert first["frames"] == [1, 5, 10] and not first["cache_hit"]
    assert preview(include_images=False)["cache_hit"] and len(calls) == 1
    checkpoint = ws.root / first["blend"]
    assert checkpoint.read_bytes() == b"packed"
    checkpoint.write_bytes(b"modified")
    first = preview()
    assert not first["cache_hit"]
    assert not preview(frames=[10, 1])["cache_hit"]
    assert not preview(parameters={"seed": 42})["cache_hit"]
    (ws.root / first["images"][0]).write_bytes(b"tampered")
    assert not preview()["cache_hit"]
    script.write_bytes(b"new")
    assert not preview()["cache_hit"]
    asset.write_bytes(b"updated")
    assert not preview()["cache_hit"]
    assert "cache_hit" not in preview(use_cache=False)
    assert len(calls) == 8 and len(messages) == 9


def test_cache_eviction_and_external_dependencies(workspace):
    ws, _, _ = workspace
    cache = BlenderRenderCache()
    path = ws.root / "box.obj"
    for i in range(33):
        cache.remember(ws, (i,), {"images": ["manual.blend"]}, [path])
    assert not cache.lookup(ws, (0,))
    assert cache.lookup(ws, (32,))["cache_hit"]
    path.write_bytes(b"changed asset")
    assert not cache.lookup(ws, (32,))
    assert (ws.root / "manual.blend").exists()
