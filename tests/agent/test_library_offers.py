import json
import os

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from clipflow.core.files import file_digest
from clipflow.core.paths import asset_directory
from clipflow.live.library.library_data import Library
from tests.helpers.compact import client, enhance, respond
from tests.helpers.compact import review as call
from tests.helpers.evidence import make_movie
from tests.helpers.library import overlay_studio, save, vfx_project

project = pytest.fixture(vfx_project)
studio = pytest.fixture(overlay_studio)


def pixabay(root, number):
    folder = root / "pixabay" / f"{number}-small"
    folder.mkdir(parents=True)
    movie = folder / "clip.mp4"
    make_movie(movie)
    (folder / "source.json").write_text(json.dumps(dict(
        title="blue, streak", display_title="Blue Streak", quality="small",
        asset_id=f"pixabay:{number}", sha256=file_digest(movie))))
    return movie


def publish(server):
    return call(server, op="publish", video="cut.mp4", why="Add light at 1s.")


def test_snapshot_then_explicit_offer(project, monkeypatch, tmp_path):
    from clipflow.picture.effects.custom_library import CustomVFXLibrary

    server = client(project.root)
    save(project)
    respond(monkeypatch, output="demo.mp4")
    result = enhance(server)
    assert result["live_version"]
    assert "library_offer" not in result
    token = call(server, op="offer")["library_offer"]["offer_id"]
    call(server, op="library", offer_id=token, selection="all")
    assert project.list_packages(personal=True) == ["wave"]
    other = tmp_path / "other"
    other.mkdir()
    row, = Library(other).page("visual", "Grid ripple")["items"]
    assert row["slug"] == "wave"
    library = CustomVFXLibrary(other)
    revision = library.inspect("wave", personal=True)["revision"]
    assert library.verified_source("wave", revision, personal=True).decode() == (project.root / "sample.py").read_text()
    assert "library_offer" not in enhance(server)


def test_selected_only_and_stale_offer(studio, tmp_path, choose_project_folder):
    from clipflow.agent import library_offers

    ws, overlay = studio
    root = tmp_path / "local"
    root.mkdir()
    choose_project_folder(root)
    old = pixabay(root, 12)
    os.utime(old, (1, 1))
    server = client(ws.root)
    make_movie(ws.root / "cut.mp4")
    ref = overlay()
    pixabay(root, 13)
    offer = publish(server)["library_offer"]
    assert [i["title"] for i in offer["items"]] == ["Warm light", "Blue Streak"]
    assert not asset_directory("overlays").exists()
    assert "library_offer" not in publish(server)
    request = dict(op="library", offer_id=offer["offer_id"])
    for invalid in ([0], [-1], [True], [1, 1], []):
        with pytest.raises(ValueError, match="distinct"):
            library_offers.resolve(ws, offer["offer_id"], invalid)
    with pytest.raises(ToolError, match="distinct"):
        call(server, **request, selection=[1, 3])
    result = call(client(ws.root), **request, selection=[1])
    assert [item["number"] for item in result["saved"]] == [1]
    assert result["skipped"] == 1
    assert ws.visual_asset("shared:overlays/" + ref.split("/", 1)[1]).is_file()
    assert not (asset_directory("overlays") / "pixabay").exists()
    with pytest.raises(ToolError, match="closed"):
        call(server, **request, selection="all")


def test_publish_offers_library_and_skip_is_final(project):
    server = client(project.root)
    save(project)
    make_movie(project.root / "cut.mp4")
    version = call(server, op="publish", video="cut.mp4", why="Add a wave at 1s.")
    offer = version["library_offer"]
    assert offer["items"] == [dict(number=1, kind="Python VFX", title="Wave")]
    assert call(server, op="library", offer_id=offer["offer_id"], selection="skip")["skipped"] == 1
    assert not project.list_packages(personal=True)
    assert "library_offer" not in call(server, op="publish", video=version["video"], why="Keep the wave visible at 1s.")
