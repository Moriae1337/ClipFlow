import json
import re
import subprocess

import av
import numpy as np
import pytest
from PIL import Image

import clipflow as cf
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.live.library.library_data import Library
from clipflow.picture.overlays.files import entries, materialize
from tests.helpers.compact import review, visuals


@pytest.mark.parametrize("alpha", [0, 127, 255])
def test_a_transparent_mov_becomes_a_shared_overlay(tmp_path, monkeypatch, alpha):
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "library"))
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
    a, b = Workspace(tmp_path / "first"), Workspace(tmp_path / "second")
    movie = a.root / "custom.MOV"
    with av.open(str(movie), "w", format="mov") as out:
        stream = out.add_stream("png", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "rgba"
        for opacity in [0 if alpha == 127 else alpha, alpha]:
            data = np.full((48, 64, 4), 255, dtype=np.uint8)
            data[:, :, 3] = opacity
            out.mux(stream.encode(av.VideoFrame.from_ndarray(data, format="rgba")))
        out.mux(stream.encode())
    options = dict(media=movie.name, slug="logo", title="Signal", description="Signal flash", tags=["flare"],
                   blend_mode="screen", personal=True)
    if alpha != 127:
        with pytest.raises(ValueError, match="transparency"):
            cf.library.save_graphics_overlay(a.root, **options)
        return

    server = create_server(a)
    local = cf.library.save_graphics_overlay(a.root, **dict(options, personal=False))
    offer = review(server, op="offer")["library_offer"]
    assert offer["items"] == [dict(number=1, kind="Overlay", title="Signal")]
    assert review(server, op="library", offer_id=offer["offer_id"], selection="all")["saved"]
    assert a.visual_asset(local).read_bytes() == movie.read_bytes()
    ref = cf.library.save_graphics_overlay(a.root, **options)
    assert ref.startswith("shared:overlays/custom/logo/")
    assert ref == cf.library.save_graphics_overlay(a.root, **dict(options, title="Other"))
    assert Library(b.root).page("visual", "Signal")["items"][0]["reference"] == ref
    item, = visuals(create_server(b), "catalog", types=["overlay"], images=False)["items"]
    assert (item["path"], item["name"], item["blend_mode"]) == (ref, "Signal", "screen")
    assert b.visual_asset(ref).read_bytes() == movie.read_bytes()
    b.visual_asset(ref).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        cf.library.save_graphics_overlay(a.root, **options)


@pytest.fixture
def project(tmp_path, monkeypatch, choose_project_folder):
    data = tmp_path / "data"
    root = tmp_path / "project"
    root.mkdir()
    for parent in (root, data):
        for name in ("overlays", "assets"):
            (parent / name).mkdir(parents=True)
    monkeypatch.delenv("CLIPFLOW_LIBRARY_DIR", raising=False)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(data))
    choose_project_folder(root)
    return root, data, Workspace(root)


def image(path, color="red"):
    Image.new("RGB", (32, 24), color).save(path)


def movie(path):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=160x90:r=30",
            "-frames:v",
            "15",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def test_pinned_copy_survives_a_changed_original(project):
    _, data, ws = project
    original = data / "assets/still.png"
    image(original)
    first = materialize(ws, "shared:assets/still.png")
    assert first == materialize(ws, "shared:assets/still.png")
    earlier = first.read_bytes()
    image(original, "blue")
    second = materialize(ws, "shared:assets/still.png")
    assert second != first and first.read_bytes() == earlier
    second.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Modified"):
        materialize(ws, "shared:assets/still.png")


def test_asset_directory_redirect_is_not_listed(project):
    root, data, ws = project
    image(data / "assets/private.png")
    try:
        (root / "assets/link").symlink_to(data / "assets", target_is_directory=True)
    except OSError:
        pytest.skip("Symbolic links not available")
    assert not entries(ws, ["assets"])
    with pytest.raises(ValueError):
        materialize(ws, "assets/link/private.png")


def test_mixed_catalog_and_metadata(project, monkeypatch):
    from clipflow.picture.overlays import catalog as ranking

    root, data, ws = project
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    call = _visuals(ws)

    def search(**options):
        return call("catalog", **options)

    image(data / "assets/Moon.png")
    labels = data / "assets/Moon.png.json"
    labels.write_text(json.dumps(dict(title="Night", tags=["lunar"], path="../escape", description="blur")))
    movie(root / "overlays/clip.mp4")
    (root / "overlays/source.json").write_text(json.dumps(dict(provider="pixabay", title="lunar blur", display_title="Lunar Flash")))
    result, images = search(intent="blur", limit=8)
    assert len(images) == 1
    files = {row["kind"]: row for row in result["items"]}
    assert files["asset"]["path"] == "shared:assets/Moon.png"
    assert re.fullmatch("project:[0-9a-f]{8}/overlays/clip.mp4", files["overlay"]["path"])
    assert files["overlay"]["license_verified"] is False
    assert files["overlay"]["name"] == "Lunar Flash"
    assert files["asset"]["name"] == "Night"
    assert all("preview" not in row for row in files.values())
    ids = {row["id"] for row in files.values()}
    library = Library(root)
    assert ids == {row["key"] for row in library.page("visual", group="Overlays", query="lunar")["items"]}
    assert search(intent="lunar", types=["asset"])[0]["total"] == 1
    assert search(scope="personal", images=False)[0]["items"] == [files["asset"]]
    filtered, images = search(types=["asset", "overlay"], scope="project", images=False)
    assert not images and filtered["items"] == [files["overlay"]]
    labels.write_text('{"description":"crescent"}')
    assert library.page("visual", group="Overlays", query="crescent")["total"] == 1
    assert search(intent="crescent")[0]["items"][0]["id"] == files["asset"]["id"]
    labels.write_text("broken")
    assert search(intent="crescent")[0]["total"] == 0
    assert search(intent=files["asset"]["id"])[0]["items"][0]["id"] == files["asset"]["id"]


def _visuals(ws):
    import asyncio

    from clipflow.agent.mcp.server import create_server

    server = create_server(ws)

    def invoke(action, **options):
        reply = asyncio.run(server.call_tool("edit_visuals", dict(action=action, options=options)))
        return json.loads(reply[0].text), [part for part in reply if part.type == "image"]

    return invoke
