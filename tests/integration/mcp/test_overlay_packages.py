"""Check editable overlay publication across projects and compact MCP sessions."""

import asyncio
import importlib.util
import json
import sys
from fractions import Fraction
from types import SimpleNamespace

import pytest

from clipflow.application.live_library import Library
from clipflow.application.mcp.graphics_sources import load_graphics_source
from clipflow.application.mcp.overlay_packages import audition_controls, checkout_overlay
from clipflow.application.mcp.visual_assets import entries
from clipflow.application.mcp.workspace import Workspace
from clipflow.infrastructure import asset_paths
from clipflow.interfaces.mcp.compact import create_compact_server
from clipflow.sdk import save_overlay_generator

SOURCE = """
import numpy as np
from clipflow.contracts.custom_vfx import VFXParams

class Settings(VFXParams):
    value: float = 0.4

def render(ctx, params):
    return np.full((ctx.height, ctx.width, 4), params.value, np.float32)
"""


@pytest.fixture
def studio(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(data))
    monkeypatch.setattr(asset_paths, "settings_path", lambda: tmp_path / "config" / "assets.json")
    root = tmp_path / "project"
    root.mkdir()
    source = root / "custom.py"
    source.write_text(SOURCE)
    spec = importlib.util.spec_from_file_location("sample_overlay", source)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)

    def save(value=0.4, personal=True, slug="simple"):
        return save_overlay_generator(
            root,
            slug,
            source=source,
            render=mod.render,
            params=mod.Settings(value=value),
            width=32,
            height=16,
            fps=Fraction(24000, 1001),
            frame_count=3,
            title="Warm light",
            description="A rising wash",
            tags=["warm"],
            blend_mode="screen",
            personal=personal,
        )

    return Workspace(root), save


def test_publication_and_compact_checkout(studio, tmp_path):
    ws, save = studio
    ref = save()
    assert save() == ref
    other = tmp_path / "other"
    other.mkdir()
    other_ws = Workspace(other)
    assert len(entries(other_ws)) == 1
    assert Library(other).page("overlays", "warm")["items"][0]["reference"] == ref
    server = create_compact_server(SimpleNamespace(workspace=other_ws))

    def call(action, **options):
        reply = asyncio.run(server.call_tool("compose_layers", dict(action=action, options=options)))
        return json.loads(reply[0].text)

    result = call("catalog", types=["overlay"], images=False)
    item = result["items"][0]
    assert item["path"] == ref and item["editable"] == "python-overlay"
    assert item["blend_mode"] == "screen"
    assert audition_controls(other_ws, ref)["controls"] == {"value": 0.4}
    info = call("overlay_source", path=ref)
    assert info["controls"] == {"value": 0.4} and info["settings_class"] == "Settings"
    assert info["function"] == "render" and info["fps_den"] == 1001
    copied = other / info["source"]
    assert copied.read_text() == SOURCE
    copied.write_text("local changes")
    assert ws.visual_asset(ref).with_name("generator.py").read_text() == SOURCE
    assert save(0.6) != ref
    assert checkout_overlay(other_ws, ref)["controls"] == {"value": 0.4}


def test_project_revision_and_path_guards(studio):
    ws, save = studio
    ref = save(personal=False)
    assert ref.startswith("overlays/custom/")
    assert load_graphics_source(ws, ref).duration_frames == 3
    assert len(entries(ws)) == 1
    with pytest.raises(ValueError):
        save(slug="../escape")
    with pytest.raises(ValueError):
        checkout_overlay(ws, "overlays/../custom/overlay.mov")


@pytest.mark.parametrize(
    "file", ["generator.py", "overlay.mov", "overlay.mov.graphics.json", "overlay.mov.json"]
)
def test_modified_files_refuse_checkout(studio, file):
    ws, save = studio
    ref = save()
    folder = ws.visual_asset(ref).parent
    (folder / file).write_bytes(b'raise RuntimeError("must never execute")')
    assert len(entries(ws)) == 1
    with pytest.raises(ValueError):
        checkout_overlay(ws, ref)
    assert not (ws.root / "output").exists()
