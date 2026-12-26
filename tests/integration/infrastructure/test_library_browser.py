"""Exercise the desktop library with project and shared media."""

import json
import runpy

from clipflow.core import paths as asset_paths
from clipflow.live.library_data import Library


def test_personal_sounds_and_recipes(tmp_path, monkeypatch):
    from clipflow import sdk

    shared = tmp_path / "data/sfxs"
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(shared.parent))
    recipes = shared / "recipes"
    recipes.mkdir(parents=True)
    (recipes / "a.json").write_text(json.dumps({"name": "Electric hit", "tracks": [{}, {}]}))
    source = tmp_path / "tone.py"
    source.write_text("def render(sample_rate, seed, pitch):\n"
                      "    import numpy as np\n"
                      "    return np.sin(np.arange(4800) * pitch / sample_rate)\n")

    draft = sdk.render_sfx_draft(tmp_path, runpy.run_path(str(source))["render"], {"pitch": 300},
                                 title="Steel", description="Spark burst", tags=["metal"])
    saved = sdk.save_sfx_generator(tmp_path, draft["path"], personal=True)
    library = Library(tmp_path)
    item, = library.page("sounds", "metal burst", group="Generators")["items"]
    assert item["title"] == "Steel" and item["reference"] == saved["path"]
    assert item["parameters"] == {"pitch": 300}
    recipe, = library.page("sounds", group="Recipes")["items"]
    assert recipe["scope"] == "personal" and "2 layers" in recipe["meta"]


def test_scene_labels_use_latest_metadata_without_renaming_renders(tmp_path):
    root = tmp_path / "output/demo/output/mcp"
    for run in ("graphics-a", "graphics-b"):
        folder = root / run / "v002"
        folder.mkdir(parents=True)
        (folder.parent / "v001").mkdir()
        (folder / "title.mov").touch()
        (folder / "title.mov.graphics.json").write_text(json.dumps({
            "id": "rush_sigil", "parameters": {"title": "Moriae"},
        }))
    rows = Library(tmp_path).listing("hyperframes")
    assert {r["title"] for r in rows} == {"Moriae · Rush Sigil", "Moriae · Rush Sigil (2)"}
    assert {r["path"] for r in rows} == {str(p) for p in root.glob("*/v002/title.mov")}


def test_scene_labels_handle_legacy_and_broken_metadata(tmp_path):
    root = tmp_path / "output/mcp"
    for run in ("orbit", "legacy", "broken"):
        folder = root / f"blender-{run}" / "v001"
        folder.mkdir(parents=True)
        (folder / "title.mov").touch()
        (folder / "title.mov.graphics.json").write_text("{")
    (root / "blender-orbit/v001/title.mov.graphics.json").write_text('{"id":"vinnytsia-orbit"}')
    (root / "blender-legacy/v001/params.json").write_text('{"subject":"YUTA","headline":"SPECIAL GRADE"}')
    rows = Library(tmp_path).listing("blender")
    assert {r["title"] for r in rows} == {"Vinnytsia Orbit", "YUTA · SPECIAL GRADE", "Blender Scene"}


def test_scenes_filter_depends_on_the_catalog_not_the_search(tmp_path, monkeypatch):
    library = Library(tmp_path)
    library._visual_version = library._media_version = ()
    rows = {"effects": [dict(key="blur", title="Blur", meta="")]}
    monkeypatch.setattr(library, "listing", lambda source: rows.get(source, []))
    page = library.page("visual", group="Scenes", offset=300)
    assert "Scenes" not in page["groups"] and page["items"][0]["key"] == "blur"
    rows["blender"] = [dict(key="intro", title="Intro", meta="")]
    assert "Scenes" in library.page("visual", "blur")["groups"]


def test_visual_filters_share_one_registry(tmp_path, monkeypatch, choose_project_folder):
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "personal"))
    monkeypatch.setattr(asset_paths, "asset_directory", lambda kind: None)
    assets = tmp_path / "assets"
    assets.mkdir()
    choose_project_folder(assets)
    (assets / "electric.png").touch()
    scene = tmp_path / "output/mcp/blender-42/v001"
    scene.mkdir(parents=True)
    (scene / "electric.mp4").touch()
    lib = Library(tmp_path)
    visual = lib.page("visual")
    assert visual["total"] == len({i["key"] for i in visual["items"]})
    assert visual["groups"] == ["Effects", "Transitions", "Overlays", "Scenes", "Mine"]
    sizes = [lib.page("visual", group=group)["total"] for group in visual["groups"]]
    assert sum(sizes[:4]) == visual["total"] and sizes[2:] == [1, 1, 2]
    assert {"Scenes", "Overlays"} <= {r["group"] for r in lib.page("visual", "electric")["items"]}
    # Matches by meaning lead in their own order, also without a common word.
    overlay, = lib.page("visual", group="Overlays")["items"]
    ranked = lib.page("visual", "electric", closest=["bloom", overlay["reference"]])["items"]
    assert [r["key"] for r in ranked[:2]] == ["bloom", overlay["key"]]


def test_sounds_come_only_from_a_chosen_folder(tmp_path, monkeypatch, choose_project_folder):
    monkeypatch.setattr(asset_paths, "asset_directory", lambda kind: None)
    lib = Library(tmp_path)
    (tmp_path / "sfxs").mkdir()
    (tmp_path / "sfxs/wind.wav").touch()
    assert not lib.page("audio")["total"]  # Only a folder the user chose is used.
    choose_project_folder(tmp_path / "sfxs")
    item, = lib.page("audio")["items"]
    assert item["source"] == "sounds" and item["scope"] == "project"


def test_media_lists_the_shots_and_songs_of_one_version(tmp_path, monkeypatch):
    from clipflow.core.workspace import Workspace
    from clipflow.live import journal
    from clipflow.live.activity import revision_key
    from clipflow.live.footage import footage
    from clipflow.source.catalog.catalog_store import SourceCatalog

    monkeypatch.delenv("CLIPFLOW_DATA_DIR", raising=False)
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "personal"))
    for name in ("episode.mp4", "other.mp4", "song.mp3", "hit.wav"):
        (tmp_path / name).write_bytes(b"x")
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    version = folder / "v1.mp4"
    version.write_bytes(b"v")
    clip = dict(asset_path="episode.mp4", source_start=2.1, source_end=3.9, timeline_start=0.0, timeline_end=1.8)
    tracks = [dict(role=role, events=[dict(path=path)]) for role, path in (("music", "song.mp3"), ("sfx", "hit.wav"))]
    (folder / f".plan-{revision_key(version)}.json").write_text(json.dumps(
        dict(edit=dict(clips=[clip]), audio=dict(tracks=tracks))))
    with SourceCatalog(Workspace(tmp_path).catalog()) as catalog, catalog.connection as db:
        db.execute("INSERT INTO sources VALUES ('s', ?)", (str(tmp_path / "episode.mp4"),))
        db.execute("INSERT INTO analyses VALUES ('a', 's', '1')")
        db.executemany("INSERT INTO shots VALUES (?, 'a', ?, ?, '{}', NULL)", [("1", 0, 2), ("2", 2, 4), ("3", 4, 9)])
        db.execute("INSERT INTO transcripts VALUES ('t', 's', 'h', '{}')")
        db.execute("INSERT INTO speech_segments VALUES ('t', 0, 5, 6, 'Run away')")
    journal.begin(folder, "1", "inspect_scene.view", dict(video="other.mp4", plan="output/mcp/x/preview.mp4"), 1.0)
    (tmp_path / "older.mp4").write_bytes(b"x")
    earlier = folder / "v0.mp4"
    earlier.write_bytes(b"\0\0\0\x08ftyp\0\0\0\x08moov\0\0\0\x08mdat")
    (folder / f".plan-{revision_key(earlier)}.json").write_text(json.dumps(
        dict(edit=dict(clips=[dict(clip, asset_path="older.mp4")], music_path="song.mp3"))))
    rows = footage(tmp_path, folder, None, version)
    assert [(r["group"], r["reference"], r.get("start"), r["meta"]) for r in rows] == [
        ("Music", "song.mp3", None, "song.mp3"), ("Not in it", "episode.mp4", 0, "episode.mp4"),
        ("In this version", "episode.mp4", 2, "episode.mp4"), ("Not in it", "episode.mp4", 4, "Run away"),
        ("Not in it", "older.mp4", 0.0, "older.mp4"), ("Not in it", "other.mp4", 0.0, "other.mp4")]
    assert not any(row["used"] for row in footage(tmp_path, folder, None, None))
