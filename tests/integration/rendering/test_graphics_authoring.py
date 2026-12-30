"""Check local graphics scaffolds and optional native cross-project rendering."""

import json
from fractions import Fraction

import pytest

from clipflow import sdk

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


def test_installed_gsap_is_copied_by_default(tmp_path, monkeypatch):
    modules = tmp_path / "node_modules"
    for name in ("hyperframes/dist/cli.js", "gsap/dist/gsap.min.js", "node.exe"):
        (modules / name).parent.mkdir(parents=True, exist_ok=True)
        (modules / name).write_text(name)
    monkeypatch.setenv("CLIPFLOW_NODE_EXE", str(modules / "node.exe"))
    monkeypatch.setenv("CLIPFLOW_HYPERFRAMES_CLI", str(modules / "hyperframes/dist/cli.js"))
    sdk.create_graphics_scene(tmp_path, "art", **GRID, engine="hyperframes")
    assert (tmp_path / "art/gsap.min.js").read_text() == "gsap/dist/gsap.min.js"


def test_a_render_that_must_fail_stops_early(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from clipflow.core.workspace import Workspace
    from clipflow.picture.graphics import graphics_revisions as revisions

    ws = Workspace(tmp_path)
    (tmp_path / "art").mkdir()
    (tmp_path / "art/index.html").write_text(
        '<!-- <script src="old.js"></script> --><script src="https://cdn.test/a.js"></script>'
        '<script src="./lib/gsap.min.js"></script>')
    monkeypatch.setattr(revisions.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**11))
    with pytest.raises(FileNotFoundError, match="lib/gsap.min.js"):
        revisions.check_render_inputs(ws, "art", "index.html", ())
    revisions.check_render_inputs(ws, "art", "index.html", ("lib/gsap.min.js",))
    monkeypatch.setattr(revisions.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**9))
    with pytest.raises(OSError, match="1.0 GB is free"):
        revisions.check_render_inputs(ws, "art", "index.html", ("lib/gsap.min.js",))


def test_missing_dependencies(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_HYPERFRAMES_CLI", raising=False)
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    with pytest.raises(FileNotFoundError, match="gsap"):
        sdk.create_graphics_scene(tmp_path, "art", **GRID, engine="hyperframes")
    with pytest.raises(FileNotFoundError, match="index.html, logo.png"):
        sdk.prepare_graphics_scene(tmp_path, "art", **GRID, engine="hyperframes", parameters={}, assets=["logo.png"])
    assert not (tmp_path / "art").exists()
