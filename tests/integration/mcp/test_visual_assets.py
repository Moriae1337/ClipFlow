"""Verify desktop and agent access to the same visual files across projects."""

import json
import re
import subprocess

import pytest
from PIL import Image

from clipflow.agent import media_tools
from clipflow.agent.jobs import EditJobs
from clipflow.core.workspace import Workspace
from clipflow.live.library_data import Library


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


@pytest.mark.parametrize(("tags", "expected"), [
    ("abstract, light, streak, beam, glow, blue, cyan", "Blue Light Streak"),
    ("star, sparkle, twinkle, pink, purple", "Pink Star Sparkle"),
    ("glowing particle, spark, ember, orange", "Orange Glowing Particle"),
    ("", "Pixabay 125"),
])
def test_legacy_pixabay_names(project, tags, expected):
    root, data, jobs = project
    folder = data / "overlays/pixabay/125-medium"
    folder.mkdir(parents=True)
    (folder / "clip.mp4").touch()
    source = folder / "source.json"
    original = json.dumps(dict(provider="pixabay", asset_id="pixabay:125", title=tags))
    source.write_text(original)
    row, = Library(root).page("overlays", "")["items"]
    assert row["title"] == expected
    assert row["reference"] == "shared:overlays/pixabay/125-medium/clip.mp4"
    assert row.get("description", "") == tags
    assert source.read_text() == original
    (folder / "clip.mp4.json").write_text('{"title":"My Overlay"}')
    assert Library(root).page("overlays", "")["items"][0]["title"] == "My Overlay"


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
    hits = [row for page in range(1, 4) for row in media_tools.search_overlays(jobs.workspace, "", None, page, 2)["results"]]
    assert [r["key"] for r in rows] == [r["asset_id"] for r in hits]
    for hit in hits:
        info = media_tools.inspect_overlay(jobs.workspace, None, asset_id=hit["asset_id"])
        assert info["path"] == hit["path"] and info["sheets"]
    assert len(lib.page("overlays", "assets same")["items"]) == 2
    assert len(media_tools.search_overlays(jobs.workspace, "same", ["shared:assets"], 1, 10)["results"]) == 1
    image(root / "assets/sub/new.jpeg")
    assert lib.page("overlays", "new.jpeg")["total"] == 1
    (root / "assets/sub/new.jpeg").unlink()
    assert not lib.page("overlays", "new.jpeg")["items"]


@pytest.mark.parametrize(
    "name",
    [
        "shared:overlays//x.png",
        "shared:sfx/a.png",
        "local:../secret.png",
    ],
)
def test_bad_asset_ids(project, name):
    with pytest.raises(ValueError):
        media_tools.import_overlay(project[2].workspace, name)


def test_versioned_import_preserves_previous_content(project):
    root, data, jobs = project
    original = data / "assets/still.png"
    image(original)
    first = media_tools.import_overlay(jobs.workspace, "shared:assets/still.png")
    assert first == media_tools.import_overlay(jobs.workspace, "shared:assets/still.png")
    earlier = (root / first["path"]).read_bytes()
    image(original, "blue")
    second = media_tools.import_overlay(jobs.workspace, "shared:assets/still.png")
    assert second["path"] != first["path"] and second["metadata_path"] != first["metadata_path"]
    assert (root / first["path"]).read_bytes() == earlier
    (root / second["path"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Modified"):
        media_tools.import_overlay(jobs.workspace, "shared:assets/still.png")


def test_asset_directory_redirect_is_not_listed(project, tmp_path):
    root, data, jobs = project
    image(data / "assets/private.png")
    try:
        (root / "assets/link").symlink_to(data / "assets", target_is_directory=True)
    except OSError:
        pytest.skip("Symbolic links not available")
    assert not media_tools.search_overlays(jobs.workspace, "", ["assets"], 1, 10)["results"]
    with pytest.raises(ValueError):
        media_tools.import_overlay(jobs.workspace, "local:assets/link/private.png")


def test_mixed_catalog_and_metadata(project, monkeypatch):
    import asyncio

    from clipflow.agent.mcp.server import create_server
    from clipflow.picture.effects.search import effect_search as vfx_catalog

    root, data, jobs = project
    monkeypatch.setattr(vfx_catalog, "semantic", lambda *_: [])
    server = create_server(jobs)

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
    assert re.fullmatch("project:[0-9a-f]{8}/overlays/clip.mp4", files["overlay"]["path"])
    assert files["overlay"]["license_verified"] is False
    assert files["overlay"]["name"] == "Lunar Glow"
    assert files["asset"]["name"] == "Night"
    assert all("preview" not in row for row in files.values())
    ids = {row["id"] for row in files.values()}
    library = Library(root)
    assert ids == {row["key"] for row in library.page("overlays", "lunar")["items"]}
    assert ids == {row["asset_id"] for row in media_tools.search_overlays(jobs.workspace, "lunar", None, 1, 10)["results"]}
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
    from clipflow.picture.trials.visual_audition import catalog

    root, data, jobs = project
    (root / "assets/broken.png").write_bytes(b"invalid")
    image(data / "assets/ok.png")
    result = catalog(Workspace(root), types=["asset"])
    assert result["items"][0]["preview"] == "unavailable"
    assert result["total"] == 2 and result["sheets"]


@pytest.fixture
def index_call(project):
    import asyncio

    from clipflow.agent.mcp.server import create_server

    server = create_server(project[2])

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


def test_index_reuses_content_and_updates_search(project, index_call, monkeypatch, choose_project_folder):
    from clipflow.picture.effects.search import effect_search as vfx_catalog
    from clipflow.picture.trials.visual_audition import catalog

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
    assert len(media_tools.search_overlays(jobs.workspace, "dusk", None, 1, 10)["results"]) == 2
    monkeypatch.setattr(vfx_catalog, "semantic", lambda *_: [])
    assert catalog(Workspace(root), intent="crimson", types=["asset"], images=False)["total"] == 2
    other = root.parent / "other"
    other.mkdir()
    choose_project_folder(None)
    assert Library(other).page("overlays", "scarlet")["total"] == 1
    choose_project_folder(root)
    src.rename(src.with_name("renamed.png"))
    assert not index_call()[1]
    image(copy, "blue")
    assert index_call("status")[0]["pending"] == 1
    assert lib.page("overlays", "scarlet")["total"] == 1


def test_index_limits_and_errors(project, index_call):
    from mcp.server.fastmcp.exceptions import ToolError

    root, data, _ = project
    (root / "assets/broken.mp4").write_bytes(b"bad")
    image(root / "assets/labelled.png")
    (root / "assets/labelled.png.json").write_text('{"description":"Author label"}')
    movie(data / "overlays/test.mp4")
    result, pics = index_call()
    assert result["failed"] == result["described"] == 1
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
