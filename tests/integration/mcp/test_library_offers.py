"""Exercise chat offers through the compact review tool."""

import json
import os

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from clipflow import sdk
from clipflow.core.files import file_digest
from clipflow.core.paths import asset_directory
from clipflow.live.library.library_data import Library
from clipflow.picture.effects import custom_recipes, personal
from clipflow.picture.overlays.packages import checkout_overlay
from tests.helpers.compact import client, event, render, respond
from tests.helpers.compact import review as call
from tests.helpers.evidence import make_movie
from tests.helpers.library import draft, overlay_studio, save, sfx_projects, vfx_project

project = pytest.fixture(vfx_project)
projects = pytest.fixture(sfx_projects)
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


def test_standalone_generator_is_searchable_and_editable(projects, monkeypatch):
    from clipflow.sound.sfx import sound_cues
    from clipflow.sound.sfx.custom import checkout_sfx

    ws, other = projects
    refreshes = []

    def refresh(workspace, folders, action):
        refreshes.append((folders, action))
        return {"state": "queued"}

    monkeypatch.setattr(sound_cues, "index_sfx", refresh)
    server = client(ws.root)
    raw = draft(ws)["path"]
    offer = call(server, op="offer")["library_offer"]
    assert len(offer["items"]) == 1 and not refreshes
    assert not asset_directory("sfx").exists()
    result = call(server, op="library", offer_id=offer["offer_id"], selection="all")
    assert result["sound_index"] == "queued" and refreshes == [(["shared:sfx"], "refresh")]
    row, = Library(other.root).page("audio", "Low bell")["items"]
    source = checkout_sfx(other, row["reference"])["source"]
    assert (other.root / source).read_bytes() == (ws.root / raw).with_name("generator.py").read_bytes()


def test_declining_generator_leaves_agent_files_alone(projects):
    ws, _ = projects
    server = client(ws.root)
    raw = draft(ws)["path"]
    offer = call(server, op="offer")["library_offer"]
    call(server, op="library", offer_id=offer["offer_id"], selection="skip")
    assert (ws.root / raw).exists() and not asset_directory("sfx").exists()


def test_standalone_local_media(studio):
    from clipflow.picture.overlays.assets import roots
    from clipflow.sound.sfx.registry import default_libraries

    ws, overlay = studio
    server = client(ws.root)
    event(server, "UserPromptSubmit")
    ref = overlay(personal=False)
    sound = sdk.save_sfx_generator(ws.root, draft(ws)["path"])
    assert ref.startswith(".clipflow-library/overlays/")
    assert next(roots(ws))[0] == ws.root / ".clipflow-library/overlays"
    assert sound["path"] in default_libraries(ws)[0].paths()
    row, = Library(ws.root).page("audio", "Low bell")["items"]
    assert row["scope"] == "project" and row["reference"] == sound["path"]
    reminder = event(server)
    assert reminder["decision"] == "block" and "op=offer" in reminder["reason"]
    assert "decision" not in event(server, active=True)
    offer = call(server, op="offer")["library_offer"]
    assert [row["kind"] for row in offer["items"]] == ["Overlay", "SFX"]
    assert not asset_directory("overlays").exists()
    assert not asset_directory("sfx").exists()
    result = call(server, op="library", offer_id=offer["offer_id"], selection="all")
    assert len(result["saved"]) == 2
    assert checkout_overlay(ws, ref)["frame_count"] == 3
    assert ws.sound_effect(sound["path"]).is_file()
    assert "library_offer" not in call(server, op="offer")


def test_no_configured_folders(studio, monkeypatch):
    ws, overlay = studio
    monkeypatch.delenv("CLIPFLOW_DATA_DIR")
    server = client(ws.root)
    ref = overlay(personal=False)
    sound = sdk.save_sfx_generator(ws.root, draft(ws)["path"])
    assert ws.visual_asset(ref).is_file()
    assert ws.sound_effect(sound["path"]).is_file()
    assert "library_offer" not in call(server, op="offer")


def test_standalone_skip_and_later_delivery(project):
    server = client(project.root)
    event(server, "UserPromptSubmit")
    save(project)
    offer = call(server, op="offer")["library_offer"]
    assert offer["items"] == [dict(number=1, kind="Python VFX", title="Wave")]
    assert "decision" not in event(server)
    call(server, op="library", offer_id=offer["offer_id"], selection="skip")
    make_movie(project.root / "cut.mp4")
    assert "library_offer" not in publish(server)
    assert not project.list_packages(personal=True)


def test_snapshot_then_explicit_offer(project, monkeypatch, tmp_path):
    from clipflow.picture.effects.python.python_library import CustomVFXLibrary

    server = client(project.root)
    save(project)
    respond(monkeypatch, output="demo.mp4")
    result = render(server)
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
    assert "library_offer" not in render(server)


def test_portable_visual_recipe(projects, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_LIBRARY_DIR", raising=False)
    ws, _ = projects
    server = client(ws.root)
    make_movie(ws.root / "cut.mp4")
    visual = custom_recipes.save_custom(ws, "Prism Glow", 30, None, {"effects": [{"kind": "flash"}]}, 12, None)
    offer = publish(server)["library_offer"]
    assert [row["title"] for row in offer["items"]] == ["Prism Glow"]
    result = call(server, op="library", offer_id=offer["offer_id"], selection="all")
    assert len(result["saved"]) == 1
    assert visual["id"][7:] in personal.keys()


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
    ref = overlay(personal=False)
    pixabay(root, 13)
    sdk.save_sfx_generator(ws.root, draft(ws)["path"], personal=False)
    offer = publish(server)["library_offer"]
    assert [i["title"] for i in offer["items"]] == ["Warm light", "Blue Streak", "Low bell"]
    assert not asset_directory("overlays").exists()
    assert "library_offer" not in publish(server)
    request = dict(op="library", offer_id=offer["offer_id"])
    for invalid in ([0], [-1], [True], [1, 1], []):
        with pytest.raises(ValueError, match="distinct"):
            library_offers.resolve(ws, offer["offer_id"], invalid)
    with pytest.raises(ToolError, match="distinct"):
        call(server, **request, selection=[1, 4])
    result = call(client(ws.root), **request, selection=[1, 3])
    assert [item["number"] for item in result["saved"]] == [1, 3]
    assert result["skipped"] == 1
    assert checkout_overlay(ws, ref)["frame_count"] == 3
    assert checkout_overlay(ws, "shared:overlays/" + ref.split("/", 1)[1])["frame_count"] == 3
    assert not (asset_directory("overlays") / "pixabay").exists()
    assert list(asset_directory("sfx").glob("custom/*/*.wav"))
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


def test_changed_package_and_new_version(tmp_path, monkeypatch, choose_project_folder):
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "local"
    root.mkdir()
    choose_project_folder(root)
    server = client(tmp_path)
    make_movie(tmp_path / "cut.mp4")
    first = pixabay(root, 99)
    token = publish(server)["library_offer"]["offer_id"]
    first.write_bytes(b"changed")
    assert call(server, op="library", offer_id=token, selection="all")["unavailable"] == [1]
    second = pixabay(root, 100)
    (second.parent / "private.txt").write_text("Exclude unrelated files")
    token = publish(server)["library_offer"]["offer_id"]
    assert call(server, op="library", offer_id=token, selection="all")["saved"][0]["title"] == "Blue Streak"
    target = asset_directory("overlays") / "pixabay" / "100-small"
    assert sorted(p.name for p in target.iterdir()) == ["clip.mp4", "source.json"]
    assert file_digest(target / "clip.mp4") == file_digest(second)
