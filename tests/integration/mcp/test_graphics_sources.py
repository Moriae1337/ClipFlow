"""Verify portable graphics metadata against workspace files."""

import hashlib
import json
import shutil

import pytest
from PIL import Image
from pydantic import ValidationError

from clipflow.application.mcp.graphics_sources import load_graphics_source, save_graphics_source
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.graphics_source import GraphicsSource


@pytest.fixture
def graphics(tmp_path):
    ws = Workspace(tmp_path)
    scene = tmp_path / "graphics" / "scene"
    scene.mkdir(parents=True)
    (scene / "index.html").write_text("<title>Test</title>", encoding="utf-8")
    (scene / "animation.js").touch()
    media = scene.parent / "title.mov"
    media.write_bytes(b"render")
    source = GraphicsSource(
        id="title",
        revision=1,
        engine="hyperframes",
        engine_version="0.10.41",
        entrypoint="scene/index.html",
        assets=("scene/animation.js",),
        parameters={"text": "Титр"},
        width=64,
        height=36,
        fps_num=30,
        duration_frames=1,
        alpha_mode="straight",
        output_sha256=hashlib.sha256(media.read_bytes()).hexdigest(),
    )
    return ws, source


@pytest.mark.parametrize("extension", ["mov", "png"])
def test_graphics_revision_is_portable_and_write_once(graphics, tmp_path, extension):
    ws, source = graphics
    media = f"graphics/title.{extension}"
    if extension == "png":
        Image.new("RGBA", (64, 36), (255, 0, 0, 128)).save(ws.root / media)
        source = source.model_copy(
            update={"output_sha256": hashlib.sha256((ws.root / media).read_bytes()).hexdigest()}
        )
    saved = save_graphics_source(ws, media, source)
    assert saved == media + ".graphics.json"
    with pytest.raises(FileExistsError):
        save_graphics_source(ws, media, source.model_copy(update={"revision": 2}))
    assert load_graphics_source(ws, media) == source

    shutil.copytree(ws.root / "graphics", tmp_path / "relocated")
    relocated = Workspace(tmp_path / "relocated")
    assert load_graphics_source(relocated, f"title.{extension}") == source


def test_graphics_rechecks_media_and_dependencies(graphics):
    ws, source = graphics
    media = "graphics/title.mov"
    with pytest.raises(FileNotFoundError, match="metadata not found"):
        load_graphics_source(ws, media)
    with pytest.raises(ValueError, match="SHA-256"):
        save_graphics_source(ws, media, source.model_copy(update={"output_sha256": "0" * 64}))
    saved = save_graphics_source(ws, media, source)
    (ws.root / media).write_bytes(b"modified render")
    with pytest.raises(ValueError, match="SHA-256"):
        load_graphics_source(ws, media)
    (ws.root / media).write_bytes(b"render")
    (ws.root / "graphics/scene/animation.js").unlink()
    with pytest.raises(FileNotFoundError, match="animation.js"):
        load_graphics_source(ws, media)
    (ws.root / saved).write_text("{", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_graphics_source(ws, media)


@pytest.mark.parametrize("name", ["../other.js", r"C:\other.js", "/other.js", "scene/file:stream"])
def test_graphics_rejects_nonlocal_dependencies(graphics, name):
    ws, source = graphics
    with pytest.raises(ValueError, match="relative graphics path"):
        save_graphics_source(ws, "graphics/title.mov", source.model_copy(update={"assets": (name,)}))
    assert not (ws.root / "graphics/title.mov.graphics.json").exists()


def test_mcp_inspects_graphics_without_writing(graphics):
    pytest.importorskip("mcp")
    import asyncio

    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.interfaces.mcp.tools import create_server

    ws, source = graphics
    media = "graphics/title.mov"

    def snapshot():
        return {p: p.read_bytes() if p.is_file() else None for p in ws.root.rglob("*")}

    async def check():
        jobs = EditJobs(ws)
        try:
            server = create_server(jobs)

            async def inspect(**args):
                result = await server.call_tool("inspect_graphics_source", args)
                return result[1] if isinstance(result, tuple) else json.loads(result[0].text)

            with pytest.raises(ToolError, match="inside the configured workspace"):
                await inspect(media="../outside.mov")
            with pytest.raises(ToolError, match="metadata not found"):
                await inspect(media=media)
            saved = save_graphics_source(ws, media, source)
            title = dict(id="impact_title", source_id=media, duration_frames=1)
            inner = dict(id="titles", source_id="@group", duration_frames=1, children=[title])
            group = dict(id="scene", source_id="@group", duration_frames=1, children=[inner])
            layers = [group, dict(id="grade", source_id="@adjustment", duration_frames=1, adjustment=True)]
            composition = "edit.composition.json"
            plan = "project.json"
            base = dict(id="base", source_id="missing.mp4", duration_frames=1)
            scene = dict(
                id="test", width=64, height=36, fps_num=30, duration_frames=1, layers=[base, *layers]
            )
            (ws.root / composition).write_text(json.dumps(scene), encoding="utf-8")
            project = {
                "edit": {
                    "music_path": "missing.wav",
                    "music_start": 0,
                    "music_end": 1,
                    "clips": [
                        dict(
                            asset_path="missing.mp4",
                            source_start=0,
                            source_end=1,
                            timeline_start=0,
                            timeline_end=1,
                        )
                    ],
                },
                "layers": layers,
            }
            (ws.root / plan).write_text(json.dumps(project), encoding="utf-8")
            before = snapshot()
            payload = await inspect(media=media)
            assert payload == {
                "media": media,
                "metadata": saved,
                "entrypoint": "graphics/scene/index.html",
                "media_hash_verified": True,
                "dependencies_present": True,
                "source": source.model_dump(mode="json"),
            }
            for target in ({"composition": composition}, {"plan": plan}):
                result = await inspect(**target, layer_id="impact_title")
                assert result == {**payload, "layer_id": "impact_title"}
            for args, error in [
                ({"media": media, "plan": plan}, "exactly one"),
                ({"media": media, "layer_id": "impact_title"}, "Do not supply"),
                ({"plan": plan}, "Supply a layer_id"),
                ({"plan": plan, "layer_id": "missing"}, "Unknown layer ID"),
                ({"composition": composition, "layer_id": "base"}, "Base is not"),
                ({"composition": composition, "layer_id": "titles"}, "Virtual layers"),
                ({"plan": plan, "layer_id": "grade"}, "Virtual layers"),
            ]:
                with pytest.raises(ToolError, match=error):
                    await inspect(**args)
            assert snapshot() == before
            layers.append(title)
            (ws.root / plan).write_text(json.dumps(project), encoding="utf-8")
            with pytest.raises(ToolError, match="Duplicate layer ID"):
                await inspect(plan=plan, layer_id="impact_title")
            (ws.root / media).write_bytes(b"changed")
            with pytest.raises(ToolError, match="SHA-256"):
                await inspect(composition=composition, layer_id="impact_title")
            (ws.root / media).write_bytes(before[ws.root / media])
            (ws.root / "graphics/scene/animation.js").unlink()
            with pytest.raises(ToolError, match="animation.js"):
                await inspect(media=media)
        finally:
            jobs.close()

    asyncio.run(check())
