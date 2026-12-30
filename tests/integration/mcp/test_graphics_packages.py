"""Exercise shared graphics packages without executing their scripts."""

import json
from hashlib import sha256

import pytest

from clipflow import sdk
from clipflow.agent.mcp.server import create_server
from clipflow.core.contracts.graphics import GraphicsSource
from clipflow.core.workspace import Workspace
from clipflow.live.library.library_data import Library
from clipflow.picture.graphics import bundle as graphics_bundle
from clipflow.picture.graphics.graphics_revisions import prepare_graphics_rerender
from clipflow.picture.graphics.sources import save_graphics_source
from clipflow.picture.overlays import assets as visual_assets
from clipflow.picture.overlays.packages import audition_controls
from tests.helpers.compact import review, visuals


@pytest.fixture
def projects(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "library"))
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
    return Workspace(tmp_path / "first"), Workspace(tmp_path / "second")


def scene(ws, engine="hyperframes"):
    root = ws.root / "draft"
    (root / "scene").mkdir(parents=True)
    entry = "scene/scene.py" if engine == "blender" else "scene/index.html"
    (root / entry).write_text("raise RuntimeError('never import this file')")
    (root / "scene/logo.png").write_bytes(b"original")
    (root / "scene/unused.jpg").write_bytes(b"private")
    (root / "params.json").write_text('{"size": 42}')
    assets = ["scene/logo.png", "params.json"]
    if engine == "blender":
        (root / "render").mkdir()
        (root / "render/scene.blend").write_bytes(b"native checkpoint")
        assets.append("render/scene.blend")
    (root / "title.mov").write_bytes(b"movie")
    source = GraphicsSource(
        id="logo", revision=2, engine=engine, engine_version="test", entrypoint=entry,
        assets=tuple(assets), parameters={"size": 42}, width=128, height=72,
        fps_num=24000, fps_den=1001, duration_frames=30, alpha_mode="straight",
        output_sha256=sha256(b"movie").hexdigest(),
    )
    save_graphics_source(ws, "draft/title.mov", source)
    return root


OPTIONS = dict(media="draft/title.mov", slug="logo", title="Signal", description="Signal flash",
               tags=["flare"], blend_mode="screen", personal=True)


def call(ws, action, **options):
    server = create_server(ws)
    return visuals(server, action, **options)


def test_hyperframes_cross_project_roundtrip(projects):
    a, b = projects
    root = scene(a)
    graphics_bundle.record_render(root)
    ref = sdk.save_graphics_overlay(a.root, **OPTIONS)
    assert ref == sdk.save_graphics_overlay(a.root, **dict(OPTIONS, title="Other"))
    assert ref.startswith("shared:overlays/custom/logo/")
    assert Library(b.root).page("overlays", "Signal")["items"][0]["reference"] == ref
    result = call(b, "catalog", types=["overlay"], images=False)
    item, = result["items"]
    assert "adapt.parameters" in result["next"]
    assert (item["path"], item["editable"], item["blend_mode"]) == (ref, "hyperframes", "screen")
    assert audition_controls(b, ref) == dict(
        editable="hyperframes", controls={"size": 42}, duration_frames=30, fps=24000 / 1001,
    )
    assert not (b.root / "output").exists()
    first = sdk.checkout_overlay_source(b.root, ref)
    second = sdk.checkout_overlay_source(b.root, ref)
    assert first["media"] != second["media"]
    assert first["controls"] == {"size": 42}
    copy = (b.root / first["media"]).parent
    assert not (copy / "scene/unused.jpg").exists()
    assert (copy / "scene/logo.png").read_bytes() == b"original"
    (b.root / first["entrypoint"]).write_text("local edit")
    assert (b.root / second["entrypoint"]).read_text().startswith("raise")
    request = prepare_graphics_rerender(b, media=second["media"], parameters={"size": 24})
    assert request["parameters"] == {"size": 24} and request["revision"] == 3
    assert request["fps"].denominator == 1001


@pytest.mark.parametrize("name", [
        "scene/logo.png",
        "title.mov",
        "title.mov.graphics.json",
        "manifest.json",
        "params.json",
    ])
def test_modified_package_cannot_be_checked_out(projects, name):
    a, b = projects
    graphics_bundle.record_render(scene(a, "blender"))
    ref = sdk.save_graphics_overlay(a.root, **OPTIONS)
    (b.visual_asset(ref).parent / name).write_bytes(b"changed")
    with pytest.raises(ValueError):
        sdk.checkout_overlay_source(b.root, ref)
    assert not (b.root / "output").exists()
    assert [item["path"] for item in visual_assets.entries(b)] == [ref]


def test_snapshot_and_project_scope(projects, choose_project_folder):
    a, b = projects
    root = scene(a)
    options = dict(OPTIONS, personal=False)
    folder = choose_project_folder(a.root)
    with pytest.raises(ValueError, match="Missing graphics package file: manifest"):
        sdk.save_graphics_overlay(a.root, **options)
    graphics_bundle.record_render(root)
    ref = sdk.save_graphics_overlay(a.root, **options)
    assert ref.startswith(folder + "/custom/")
    choose_project_folder(None)
    assert visual_assets.entries(b) == []
    assert sdk.checkout_overlay_source(a.root, ref)["engine"] == "hyperframes"
    (root / "scene/logo.png").write_bytes(b"alternate source")
    choose_project_folder(a.root)
    with pytest.raises(ValueError, match="checksum"):
        sdk.save_graphics_overlay(a.root, **options)
    (root / "manifest.json").unlink()
    graphics_bundle.record_render(root)
    assert sdk.save_graphics_overlay(a.root, **options) != ref


def test_bounded_control_hint_and_damaged_sidecar(projects):
    a, b = projects
    root = scene(a)
    params = {"title": "Signal", "accent": "#00ccff", "nested": {"value": 3}, "long": "x" * 200}
    params.update({f"value{i}": i for i in range(10)})
    path = root / "title.mov.graphics.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), parameters=params)))
    (root / "params.json").write_text(json.dumps(params))
    graphics_bundle.record_render(root)
    ref = sdk.save_graphics_overlay(a.root, **OPTIONS)
    hint = audition_controls(b, ref)
    assert hint["more_controls"] and len(hint["controls"]) == 8
    assert hint["controls"]["accent"] == "#00ccff"
    assert not {"nested", "long"}.intersection(hint["controls"])
    b.visual_asset(ref).with_name(path.name).write_text("{}")
    assert audition_controls(b, ref) == {}


@pytest.mark.parametrize("name", ["scene/../../logo.png", "scene/logo.PNG", "scene/c:logo"])
def test_unsafe_or_conflicting_dependency(projects, name):
    a, _ = projects
    root = scene(a)
    metadata = root / "title.mov.graphics.json"
    data = json.loads(metadata.read_text())
    data["assets"].append(name)
    metadata.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        sdk.save_graphics_overlay(a.root, **OPTIONS)


@pytest.mark.parametrize("alpha", [0, 127, 255])
def test_external_mov(projects, alpha):
    import av
    import numpy as np

    a, b = projects
    movie = a.root / ("title.mov" if alpha == 127 else "custom.MOV")
    (a.root / "manifest.json").write_text("{}")
    with av.open(str(movie), "w", format="mov") as out:
        stream = out.add_stream("png", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "rgba"
        for opacity in [0 if alpha == 127 else alpha, alpha]:
            data = np.full((48, 64, 4), 255, dtype=np.uint8)
            data[:, :, 3] = opacity
            out.mux(stream.encode(av.VideoFrame.from_ndarray(data, format="rgba")))
        out.mux(stream.encode())
    options = dict(OPTIONS, media=movie.name)
    if alpha != 127:
        with pytest.raises(ValueError, match="transparency"):
            sdk.save_graphics_overlay(a.root, **options)
        return

    server = create_server(a)
    local = sdk.save_graphics_overlay(a.root, **dict(options, personal=False))
    offer = review(server, op="offer")["library_offer"]
    assert offer["items"] == [dict(number=1, kind="Overlay", title="Signal")]
    assert review(server, op="library", offer_id=offer["offer_id"], selection="all")["saved"]
    assert a.visual_asset(local).read_bytes() == movie.read_bytes()
    ref = sdk.save_graphics_overlay(a.root, **options)
    assert ref == sdk.save_graphics_overlay(a.root, **options)
    assert Library(b.root).page("overlays", "Signal")["items"][0]["reference"] == ref
    item, = call(b, "catalog", types=["overlay"], images=False)["items"]
    assert item["path"] == ref and not item.get("editable")
    assert b.visual_asset(ref).read_bytes() == movie.read_bytes()
    with pytest.raises(ValueError, match="no editable source"):
        sdk.checkout_overlay_source(b.root, ref)
    b.visual_asset(ref).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        sdk.save_graphics_overlay(a.root, **options)
