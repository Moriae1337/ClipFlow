"""Check local graphics scaffolds and optional native cross-project rendering."""

import json
import os
from fractions import Fraction
from pathlib import Path

import pytest

from clipflow import sdk
from clipflow.application.mcp.blender_revisions import blender_fingerprint, run_blender_revision
from clipflow.application.mcp.graphics_revisions import (
    graphics_fingerprint, prepare_graphics_rerender, render_graphics_revision,
)
from clipflow.application.mcp.workspace import Workspace
from clipflow.infrastructure import asset_paths
from clipflow.infrastructure.blender_path import blender_path
from clipflow.infrastructure.graphics_paths import hyperframes_paths

GRID = dict(source_id="pulse", width=320, height=180, fps=24, duration_frames=6)


@pytest.mark.parametrize("engine", ["blender", "hyperframes"])
def test_create_then_prepare_existing_script(tmp_path, engine):
    library = tmp_path / "local.js"
    library.write_text("throw Error('do not execute')")
    opts = dict(GRID, engine=engine, fps=Fraction(24000, 1001))
    extra = {"gsap": library} if engine == "hyperframes" else {}
    created = sdk.create_graphics_scene(tmp_path, "art", **opts, **extra)
    assert (created["fps_num"], created["fps_den"]) == (24000, 1001)
    entry = tmp_path / "art" / ("index.html" if extra else "scene.py")
    if not extra:
        compile(entry.read_text(), str(entry), "exec")
    else:
        assert (entry.parent / "gsap.min.js").read_bytes() == library.read_bytes()
    entry.write_text("custom artwork")
    with pytest.raises(FileExistsError):
        sdk.create_graphics_scene(tmp_path, "art", **opts, **extra)
    prepared = sdk.prepare_graphics_scene(
        tmp_path, "art", **opts, parameters=created["parameters"], assets=created["assets"],
    )
    assert json.loads(json.dumps(prepared)) == created
    assert entry.read_text() == "custom artwork"


@pytest.mark.parametrize("name", ["../file", "/file", "D:/file", "scene.py", "SCENE.PY"])
def test_reject_bad_paths(tmp_path, name):
    with pytest.raises(ValueError):
        sdk.prepare_graphics_scene(tmp_path, "art", **GRID, engine="blender", parameters={}, assets=[name])


def test_missing_dependencies(tmp_path):
    with pytest.raises(FileNotFoundError, match="gsap"):
        sdk.create_graphics_scene(tmp_path, "art", **GRID, engine="hyperframes")
    with pytest.raises(FileNotFoundError, match="index.html, logo.png"):
        sdk.prepare_graphics_scene(tmp_path, "art", **GRID, engine="hyperframes", parameters={}, assets=["logo.png"])
    assert not (tmp_path / "art").exists()


@pytest.mark.parametrize("engine", ["blender", "hyperframes"])
def test_native_draft_replay(tmp_path, monkeypatch, engine):
    import av
    import numpy as np

    blender = engine == "blender"
    if blender and not os.environ.get("CLIPFLOW_BLENDER_EXE"):
        pytest.skip("Needs a configured Blender")
    if not blender and not os.environ.get("CLIPFLOW_TEST_GSAP"):
        pytest.skip("Needs configured HyperFrames and a trusted local GSAP file")
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(asset_paths, "settings_path", lambda: tmp_path / "settings.json")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a, b = Workspace(tmp_path / "a"), Workspace(tmp_path / "b")
    extra = {} if blender else {"gsap": Path(os.environ["CLIPFLOW_TEST_GSAP"])}
    options = sdk.create_graphics_scene(a.root, "art", **GRID, engine=engine, **extra)

    def render(ws, request):
        if blender:
            return run_blender_revision(ws, blender_path(), request, trusted=True,
                                        approved_fingerprint=blender_fingerprint(ws, request))
        node, cli = hyperframes_paths()
        approved = graphics_fingerprint(ws, request["scene"], request["assets"], request["parameters"])
        return render_graphics_revision(ws, node=node, cli=cli, **request, trusted=True, approved_fingerprint=approved)

    def pixels(path):
        with av.open(str(path)) as movie:
            return [frame.to_ndarray(format="rgba") for frame in movie.decode(video=0)]

    options.pop("engine")
    options.update(fps=Fraction(options.pop("fps_num"), options.pop("fps_den")), revision=1)
    if blender:
        options.update(engine=engine, require_transparency=True)
    first = render(a, options)
    ref = sdk.save_graphics_overlay(a.root, "pulse", media=first["media"], title="Pulse",
                                    description="Editable pulse", tags=["pulse"], personal=True)
    before = a.visual_asset(ref).read_bytes()
    copy = sdk.checkout_overlay_source(b.root, ref)
    a.root.rename(tmp_path / "offline")
    controls = {"size": 1.2} if blender else {"title": "I", "ink": "#22ee77"}
    second = render(b, prepare_graphics_rerender(b, media=copy["media"], parameters=controls))
    old = pixels(b.root / copy["media"])
    new = pixels(b.root / second["media"])
    assert len(old) == len(new) == GRID["duration_frames"]
    assert not np.array_equal(old[0], old[-1])
    old_area, new_area = (np.count_nonzero(frames[-1][:, :, 3]) for frames in (old, new))
    if blender:
        assert new_area > old_area > 0
    else:
        assert old_area > new_area > 0
        assert new[-1][:, :, 1].max() > new[-1][:, :, 0].max()
    assert b.visual_asset(ref).read_bytes() == before
