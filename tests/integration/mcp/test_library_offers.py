"""Exercise chat offers through the compact review tool."""

import json
import os

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from clipflow import sdk
from clipflow.core.files import file_digest
from clipflow.core.paths import asset_directory
from clipflow.picture.effects import custom_recipes, personal
from clipflow.picture.overlays.packages import checkout_overlay
from clipflow.sound.sfx.sfx_recipes import inspect_sfx_recipe, save_sfx_recipe
from tests.integration.audio.test_custom_sfx import draft, projects
from tests.integration.mcp.test_codex_workflow import call, client, frames, key, render, respond
from tests.integration.mcp.test_live_events import make_movie
from tests.integration.mcp.test_overlay_packages import studio
from tests.integration.rendering.test_custom_vfx_library import project, save


def pixabay(root, number):
    folder = root / "pixabay" / f"{number}-small"
    folder.mkdir(parents=True)
    movie = folder / "clip.mp4"
    make_movie(movie)
    (folder / "source.json").write_text(json.dumps(dict(
        title="blue, streak", quality="small", asset_id=f"pixabay:{number}", sha256=file_digest(movie))))
    return movie


def publish(server):
    return call(server, op="publish", task_scope="targeted", video="cut.mp4", why="Add light at 1s.")


def test_automatic_targeted_snapshot(project, monkeypatch):
    server = client(project.root)
    save(project)
    respond(monkeypatch, video="demo.mp4")
    result = render(server, task_scope="targeted")
    assert result["live_version"]
    token = result["library_offer"]["offer_id"]
    call(server, op="library", offer_id=token, selection="all")
    assert project.list_packages(personal=True) == ["wave"]
    assert "library_offer" not in render(server, task_scope="targeted")


def test_portable_recipes_only(projects, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_LIBRARY_DIR", raising=False)
    ws, other = projects
    server = client(ws.root)
    make_movie(ws.root / "cut.mp4")
    visual = custom_recipes.save_custom(ws, "Prism Glow", 30, None, {"effects": [{"kind": "bloom"}]}, 12, None, False)
    refs = [sdk.save_sfx_generator(ws.root, draft(ws, pitch)["path"], personal=True)["path"]
            for pitch in (125, 1200)]
    take = sdk.audition_sfx(ws.root, "base.wav", 0, 2, 1, paths=refs)["takes"][-1]
    sound = save_sfx_recipe(ws, "Steel", take["plan"], take["audio_lock"]["version"], ["Sound 1", "Sound 2"], 1)
    offer = publish(server)["library_offer"]
    assert [row["title"] for row in offer["items"]] == ["Prism Glow", "Steel"]
    result = call(server, op="library", offer_id=offer["offer_id"], selection="all")
    assert len(result["saved"]) == 2
    assert visual["id"][7:] in personal.keys("vfx")
    assert not inspect_sfx_recipe(other, sound["recipe_id"], personal=True)["source_issues"]


def test_selected_only_and_stale_offer(studio, tmp_path, choose_project_folder):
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


def test_full_review_defers_offer_and_skip_is_final(project):
    server = client(project.root)
    key(server)
    save(project)
    make_movie(project.root / "cut.mp4")
    version = call(server, op="publish", video="cut.mp4", why="Add a wave at 1s.")
    assert "library_offer" not in version
    frames(server, "cut.mp4")
    step = call(server, op="advance", stage="refine", outcome="keep", observation="Wave reads clearly.")
    assert "library_offer" not in step
    frames(server, "cut.mp4")
    result = call(server, op="advance", stage="review", outcome="verified", observation="Motion checked.")
    offer = result["library_offer"]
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
