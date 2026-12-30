"""Verify portable graphics metadata against workspace files."""

import hashlib
import shutil

import pytest
from PIL import Image
from pydantic import ValidationError

from clipflow.core.contracts.graphics import GraphicsSource
from clipflow.core.workspace import Workspace
from clipflow.picture.graphics.sources import load_graphics_revision, save_graphics_source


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
        parameters={"text": "Title — scene one"},
        width=64,
        height=36,
        fps_num=30,
        duration_frames=1,
        alpha_mode="straight",
        output_sha256=hashlib.sha256(media.read_bytes()).hexdigest(),
    )
    return ws, source


def test_graphics_revision_is_portable_and_write_once(graphics, tmp_path):
    ws, source = graphics
    media = "graphics/title.png"
    Image.new("RGBA", (64, 36), (255, 0, 0, 128)).save(ws.root / media)
    source = source.model_copy(
        update={"output_sha256": hashlib.sha256((ws.root / media).read_bytes()).hexdigest()}
    )
    saved = save_graphics_source(ws, media, source)
    assert saved == media + ".graphics.json"
    with pytest.raises(FileExistsError):
        save_graphics_source(ws, media, source.model_copy(update={"revision": 2}))
    loaded = load_graphics_revision(ws, media)
    assert loaded.source == source
    assert loaded.entrypoint == "graphics/scene/index.html"
    assert loaded.metadata == saved

    shutil.copytree(ws.root / "graphics", tmp_path / "relocated")
    relocated = Workspace(tmp_path / "relocated")
    moved = load_graphics_revision(relocated, "title.png")
    assert moved.source == source
    assert moved.entrypoint == "scene/index.html"
    assert moved.metadata == "title.png.graphics.json"


def test_graphics_rechecks_media_and_dependencies(graphics):
    ws, source = graphics
    media = "graphics/title.mov"
    with pytest.raises(FileNotFoundError, match="metadata not found"):
        load_graphics_revision(ws, media)
    with pytest.raises(ValueError, match="SHA-256"):
        save_graphics_source(ws, media, source.model_copy(update={"output_sha256": "0" * 64}))
    saved = save_graphics_source(ws, media, source)
    (ws.root / media).write_bytes(b"modified render")
    with pytest.raises(ValueError, match="SHA-256"):
        load_graphics_revision(ws, media)
    (ws.root / media).write_bytes(b"render")
    (ws.root / "graphics/scene/animation.js").unlink()
    with pytest.raises(FileNotFoundError, match="animation.js"):
        load_graphics_revision(ws, media)
    (ws.root / saved).write_text("{", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_graphics_revision(ws, media)


def test_graphics_rejects_nonlocal_dependencies(graphics):
    ws, source = graphics
    for name in ("../other.js", r"C:\other.js", "/other.js", "scene/file:stream"):
        with pytest.raises(ValueError, match="relative graphics path"):
            save_graphics_source(ws, "graphics/title.mov", source.model_copy(update={"assets": (name,)}))
        assert not (ws.root / "graphics/title.mov.graphics.json").exists()
