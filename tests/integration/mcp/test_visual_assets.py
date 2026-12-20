"""Verify desktop and agent access to the same visual files across projects."""

import json
import subprocess

import pytest
from PIL import Image

from clipflow.application.live_library import Library
from clipflow.application.mcp import overlay_layers
from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.visual_assets import materialize
from clipflow.application.mcp.workspace import Workspace
from clipflow.infrastructure import asset_paths
from clipflow.interfaces.mcp.vfx import BlendSource


@pytest.fixture
def project(tmp_path, monkeypatch):
    data = tmp_path / "data"
    root = tmp_path / "project"
    root.mkdir()
    for parent in (root, data):
        for name in ("overlays", "assets"):
            (parent / name).mkdir(parents=True)
    monkeypatch.delenv("CLIPFLOW_LIBRARY_DIR", raising=False)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(data))
    monkeypatch.setattr(asset_paths, "settings_path", lambda: tmp_path / "config" / "assets.json")
    jobs = EditJobs(Workspace(root))
    try:
        yield root, data, jobs
    finally:
        jobs.close()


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


def test_same_ids_filters_and_refresh(project):
    root, data, jobs = project
    lib = Library(root)
    assert not lib.listing("overlays")
    for parent in (root, data):
        for folder in ("assets", "overlays"):
            image(parent / folder / "same.png")
    (root / "assets/sub").mkdir()
    image(root / "assets/sub/photo.JPG")
    image(data / "assets/test.webp")
    (root / "assets/skip.txt").write_text("skip")
    rows = lib.listing("overlays")
    assert len(rows) == len({r["key"] for r in rows}) == 6
    hits = [row for page in range(1, 4) for row in jobs.search_overlays("", None, page, 2)["results"]]
    assert [r["key"] for r in rows] == [r["asset_id"] for r in hits]
    for hit in hits:
        info = jobs.inspect_overlay(None, asset_id=hit["asset_id"])
        assert info["path"] == hit["path"] and info["sheets"]
    assert len(lib.page("overlays", "assets same")["items"]) == 2
    assert len(jobs.search_overlays("same", ["shared:assets"], 1, 10)["results"]) == 1
    image(root / "assets/sub/new.jpeg")
    assert lib.page("overlays", "new.jpeg")["total"] == 1
    (root / "assets/sub/new.jpeg").unlink()
    assert not lib.page("overlays", "new.jpeg")["items"]


def test_override_is_shared_and_never_falls_back(project, tmp_path):
    root, data, jobs = project
    override = tmp_path / "other"
    override.mkdir()
    image(override / "custom.png")
    image(data / "overlays/unwanted.png")
    image(root / "assets/local.png")
    config = asset_paths.settings_path()
    config.parent.mkdir()
    config.write_text(json.dumps({"overlays": str(override)}))
    lib = Library(root)
    assert lib.page("overlays", "custom")["total"] == 1
    override.rename(tmp_path / "offline")
    assert [r["title"] for r in lib.listing("overlays")] == ["local"]
    assert [r["title"] for r in jobs.search_overlays("", None, 1, 10)["results"]] == ["local"]
    with pytest.raises(ValueError):
        jobs.inspect_overlay("shared:overlays/unwanted.png")


@pytest.mark.parametrize(
    "name",
    [
        "shared:assets/../secret.png",
        "shared:overlays//x.png",
        "shared:sfx/a.png",
        "shared:assets/C:/x.png",
        "local:../secret.png",
    ],
)
def test_bad_asset_ids(project, name):
    with pytest.raises(ValueError):
        project[2].import_overlay(name)


def test_versioned_import_preserves_previous_content(project):
    root, data, jobs = project
    original = data / "assets/still.png"
    image(original)
    first = jobs.import_overlay("shared:assets/still.png")
    assert first == jobs.import_overlay("shared:assets/still.png")
    earlier = (root / first["path"]).read_bytes()
    image(original, "blue")
    second = jobs.import_overlay("shared:assets/still.png")
    assert second["path"] != first["path"] and second["metadata_path"] != first["metadata_path"]
    assert (root / first["path"]).read_bytes() == earlier
    (root / second["path"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Modified"):
        jobs.import_overlay("shared:assets/still.png")


@pytest.mark.parametrize("filename", ["a.png", "a.jpg", "a.jpeg", "a.webp", "a.mp4"])
def test_blend_then_reopen_without_library(project, filename):
    from clipflow.application.mcp.vfx import audition

    root, data, jobs = project
    ws = jobs.workspace
    movie(root / "base.mp4")
    source = data / "assets" / filename
    if filename.endswith(".mp4"):
        movie(source)
    else:
        image(source)
    ref = "shared:assets/" + filename
    assert jobs.inspect_overlay(ref)["sheets"]
    trial = audition(ws, "base.mp4", 0, 8, ["blend:screen"], overlay=BlendSource(path=ref))
    assert trial["sheets"]
    data.rename(data.with_name("unmounted"))
    result = jobs.add_overlay(**trial["items"][0]["settings"])
    plan = overlay_layers.load_composition_plan(ws, result["composition"])
    pinned = root / plan.layers[-1].source_id
    assert pinned.is_relative_to(root) and pinned.is_file()
    assert pinned.suffix == (".mp4" if filename.endswith("mp4") else ".png")
    preview = overlay_layers.preview_composition(ws, result["composition"], 0, 8)
    assert (root / preview["preview"]).is_file()


def test_webp_alpha_and_jpeg_orientation(project):
    root, _, jobs = project
    webp = root / "assets/mark.webp"
    Image.new("RGBA", (12, 18), (255, 0, 0, 96)).save(webp, lossless=True)
    normalized = materialize(jobs.workspace, "assets/mark.webp")
    with Image.open(normalized) as im:
        assert im.getpixel((2, 2)) == (255, 0, 0, 96)
    photo = root / "assets/photo.jpg"
    orientation = Image.Exif()
    orientation[274] = 6
    Image.new("RGB", (32, 24), "green").save(photo, exif=orientation)
    info = jobs.inspect_overlay("assets/photo.jpg")
    assert (info["width"], info["height"]) == (24, 32)
    with Image.open(materialize(jobs.workspace, "assets/photo.jpg")) as im:
        assert im.size == (24, 32)


def test_automatic_shared_import_on_add(project):
    root, data, jobs = project
    movie(root / "base.mp4")
    image(data / "overlays/mark.png")
    saved = jobs.add_overlay(
        video="base.mp4", path="shared:overlays/mark.png", layer_id="mark", start_frame=0, duration_frames=8
    )
    (data / "overlays/mark.png").unlink()
    result = overlay_layers.preview_composition(jobs.workspace, saved["composition"], 0, 8)
    assert (root / result["preview"]).is_file()


def test_asset_directory_redirect_is_not_listed(project, tmp_path):
    root, data, jobs = project
    image(data / "assets/private.png")
    try:
        (root / "assets/link").symlink_to(data / "assets", target_is_directory=True)
    except OSError:
        pytest.skip("Symbolic links not available")
    assert not jobs.search_overlays("", ["assets"], 1, 10)["results"]
    with pytest.raises(ValueError):
        jobs.import_overlay("local:assets/link/private.png")


def test_mixed_catalog_and_metadata(project, monkeypatch):
    import asyncio

    from clipflow.application.editing import vfx_catalog
    from clipflow.interfaces.mcp.compact import create_compact_server

    root, data, jobs = project
    monkeypatch.setattr(vfx_catalog, "semantic", lambda *_: [])
    server = create_compact_server(jobs)

    def search(**options):
        reply = asyncio.run(server.call_tool("compose_layers", dict(action="catalog", options=options)))
        return json.loads(reply[0].text), [part for part in reply if part.type == "image"]

    image(data / "assets/Moon.png")
    labels = data / "assets/Moon.png.json"
    labels.write_text(json.dumps(dict(title="Night", tags=["lunar"], path="../escape", description="glow")))
    movie(root / "overlays/clip.mp4")
    (root / "overlays/source.json").write_text(json.dumps(dict(provider="pixabay", title="lunar glow")))
    result, images = search(intent="glow", limit=8)
    assert len(images) == 1
    assert result["items"][0]["id"] == "glow"
    files = {row["route"]: row for row in result["items"] if row["engine"] == "media"}
    assert files["asset"]["path"] == "shared:assets/Moon.png"
    assert files["overlay"]["path"] == "overlays/clip.mp4"
    assert files["overlay"]["license_verified"] is False
    assert files["asset"]["name"] == "Night"
    assert all("preview" not in row for row in files.values())
    ids = {row["id"] for row in files.values()}
    library = Library(root)
    assert ids == {row["key"] for row in library.page("overlays", "lunar")["items"]}
    assert ids == {row["asset_id"] for row in jobs.search_overlays("lunar", None, 1, 10)["results"]}
    assert search(intent="lunar", placement="shot")[0]["total"] == 0
    assert search(intent="lunar", types=["vfx"])[0]["total"] == 0
    filtered, images = search(types=["asset", "overlay"], scope="project", images=False)
    assert not images and filtered["items"] == [files["overlay"]]
    labels.write_text('{"description":"crescent"}')
    assert library.page("overlays", "crescent")["total"] == 1
    assert search(intent="crescent")[0]["items"][0]["id"] == files["asset"]["id"]
    labels.write_text("broken")
    assert search(intent="crescent")[0]["total"] == 0
    assert search(intent=files["asset"]["id"])[0]["items"][0]["id"] == files["asset"]["id"]


def test_broken_media_keeps_ranked_results(project):
    from clipflow.application.mcp.vfx import catalog

    root, data, jobs = project
    (root / "assets/broken.png").write_bytes(b"invalid")
    image(data / "assets/ok.png")
    result = catalog(Workspace(root), types=["asset"])
    assert result["items"][0]["preview"] == "unavailable"
    assert result["total"] == 2 and result["sheets"]


@pytest.fixture
def index_call(project):
    import asyncio

    from clipflow.interfaces.mcp.compact import create_compact_server

    server = create_compact_server(project[2])

    def call(op="next", **options):
        args = dict(action="index_assets", options=dict(op=op, **options))
        reply = asyncio.run(server.call_tool("compose_layers", args))
        return json.loads(reply[0].text), [p for p in reply if p.type == "image"]

    return call


def submission(row):
    return dict(
        id=row["id"],
        title="Sunset",
        description="Red rectangle",
        tags=["solid", "red", "rectangle", "flat"],
        synonyms=["crimson", "scarlet", "warm"],
        usage=["dusk", "danger"],
    )


def test_index_reuses_content_and_updates_search(project, index_call, monkeypatch):
    from clipflow.application.editing import vfx_catalog
    from clipflow.application.mcp.vfx import catalog

    root, data, jobs = project
    src = data / "assets/test.png"
    image(src)
    copy = root / "assets/other.png"
    copy.write_bytes(src.read_bytes())
    lib = Library(root)
    assert not lib.page("overlays", "scarlet")["items"]
    status, pictures = index_call("status")
    assert status["pending"] == status["duplicates"] == 1 and not pictures
    batch, pictures = index_call()
    assert len(pictures) == 1
    saved, _ = index_call("save", items=[submission(batch["items"][0])])
    assert saved["saved"] == 1 and not saved["pending"]
    assert lib.page("overlays", "scarlet")["total"] == 2
    assert len(jobs.search_overlays("dusk", None, 1, 10)["results"]) == 2
    monkeypatch.setattr(vfx_catalog, "semantic", lambda *_: [])
    assert catalog(Workspace(root), intent="crimson", types=["asset"], images=False)["total"] == 2
    other = root.parent / "other"
    other.mkdir()
    assert Library(other).page("overlays", "scarlet")["total"] == 1
    src.rename(src.with_name("renamed.png"))
    assert not index_call()[1]
    image(copy, "blue")
    assert index_call("status")[0]["pending"] == 1
    assert lib.page("overlays", "scarlet")["total"] == 1


def test_index_rejects_stale_or_invalid_batches(project, index_call):
    from mcp.server.fastmcp.exceptions import ToolError

    root, data, _ = project
    image(root / "assets/a.png")
    path = data / "assets/b.png"
    image(path, "blue")
    batch = [submission(row) for row in index_call()[0]["items"]]
    with pytest.raises(ToolError):
        index_call("save", items=[dict(batch[0], tags=[])])
    with pytest.raises(ToolError):
        index_call("save", items=[batch[0], batch[0]])
    image(path, "green")
    with pytest.raises(ToolError):
        index_call("save", items=batch)
    assert index_call("status")[0]["indexed"] == 0
    assert not (data / "library/visual-labels-v1.sqlite3").exists()


def test_index_limits_and_errors(project, index_call):
    from mcp.server.fastmcp.exceptions import ToolError

    root, data, _ = project
    (root / "assets/broken.mp4").write_bytes(b"bad")
    (root / "overlays/text.ass").write_text("invalid")
    image(root / "assets/labelled.png")
    (root / "assets/labelled.png.json").write_text('{"description":"Author label"}')
    movie(data / "overlays/test.mp4")
    result, pics = index_call()
    assert result["failed"] == result["described"] == result["subtitles"] == 1
    assert len(pics) == 1 and result["items"][0]["kind"] == "video"
    assert not index_call(scope="project")[1]
    assert index_call(scope="shared")[0]["pending"] == 1
    with pytest.raises(ToolError):
        index_call(limit=11)


def test_index_batch_limit_and_manual_override(project, index_call):
    root, data, _ = project
    for i in range(11):
        image(root / f"assets/{i:02}.png", (i, 0, 0))
    batch, pics = index_call()
    assert batch["pending"] == 11 and len(pics) == 10
    index_call("save", items=[submission(row) for row in batch["items"]])
    remaining, pics = index_call()
    assert remaining["pending"] == len(pics) == 1
    (root / "assets/00.png.json").write_text('{"title":"Manual","tags":["custom"]}')
    library = Library(root)
    assert library.page("overlays", "manual")["total"] == 1
    assert library.page("overlays", "scarlet")["total"] == 9
