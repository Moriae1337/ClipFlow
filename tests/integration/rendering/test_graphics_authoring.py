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


def test_missing_dependencies(tmp_path):
    with pytest.raises(FileNotFoundError, match="gsap"):
        sdk.create_graphics_scene(tmp_path, "art", **GRID, engine="hyperframes")
    with pytest.raises(FileNotFoundError, match="index.html, logo.png"):
        sdk.prepare_graphics_scene(tmp_path, "art", **GRID, engine="hyperframes", parameters={}, assets=["logo.png"])
    assert not (tmp_path / "art").exists()
