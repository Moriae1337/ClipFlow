"""Exercise the desktop library with project and shared media."""

import json
import runpy

import pytest

from clipflow.core import paths as asset_paths
from clipflow.live.library.library_data import Library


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
    page = library.page("audio")
    assert {"Sounds", "Audio Effects", "Generators", "Recipes", "Mine"} <= set(page["groups"])
    assert library.page("audio", group="Generators")["items"][0]["title"] == "Steel"
    assert library.page("audio", group="Recipes")["items"][0]["title"] == "Electric hit"


def test_audio_refinements_keep_literal_and_semantic_matches_separate(tmp_path, monkeypatch):
    library = Library(tmp_path)
    sounds = [dict(key=name, title=name, kind="sound", meta="") for name in ("Wind", "Window", "Rain")]
    monkeypatch.setattr(library, "listing", lambda source: sounds if source == "sounds" else [])

    def titles(query, closest=()):
        return [row["title"] for row in library.page("audio", query, closest=closest)["items"]]

    assert titles("wind") == ["Wind", "Window"]
    assert titles("WIND", ["Rain"]) == ["Rain", "Wind", "Window"]
    assert titles("windo") == ["Window"]
    assert titles("win") == ["Wind", "Window"]
    sounds[0] = dict(sounds[0], title="Air")
    assert titles("win") == ["Window"]


def test_transitions_filter_depends_on_the_catalog_not_the_search(tmp_path, monkeypatch):
    library = Library(tmp_path)
    library._visual_version = library._media_version = ()
    rows = {"effects": [dict(key="blur", title="Blur", meta="")]}
    monkeypatch.setattr(library, "listing", lambda source: rows.get(source, []))
    page = library.page("visual", group="Transitions", offset=300)
    assert "Transitions" not in page["groups"] and page["items"][0]["key"] == "blur"
    rows["transitions"] = [dict(key="intro", title="Intro", meta="")]
    assert "Transitions" in library.page("visual", "blur")["groups"]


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
    assert visual["groups"] == ["Effects", "Overlays", "Mine"]
    sizes = [lib.page("visual", group=group)["total"] for group in visual["groups"]]
    assert sum(sizes[:2]) == visual["total"] and sizes[1:] == [1, 1]
    # The render of an edit is not a library item until the user saves it.
    assert [r["group"] for r in lib.page("visual", "electric")["items"]] == ["Overlays"]
    # Matches by meaning lead in their own order, also without a common word.
    overlay, = lib.page("visual", group="Overlays")["items"]
    ranked = lib.page("visual", "electric", closest=["fx:glow", overlay["reference"]])["items"]
    assert [r["key"] for r in ranked[:2]] == ["fx:glow", overlay["key"]]


def test_sounds_come_only_from_a_chosen_folder(tmp_path, monkeypatch, choose_project_folder):
    monkeypatch.setattr(asset_paths, "asset_directory", lambda kind: None)
    lib = Library(tmp_path)
    (tmp_path / "sfxs").mkdir()
    (tmp_path / "sfxs/wind.wav").touch()
    assert not lib.page("audio", group="Sounds")["total"]  # Only a folder the user chose is used.
    choose_project_folder(tmp_path / "sfxs")
    item, = lib.page("audio", group="Sounds")["items"]
    assert item["source"] == "sounds" and item["scope"] == "project"


def test_sound_listing_retries_a_failed_project_switch(tmp_path, monkeypatch, choose_project_folder):
    from unittest.mock import Mock

    from clipflow.live.library import library_data

    scan = Mock(side_effect=[[{"title": "Wind"}], OSError("Offline"), [], [{"title": "Rain"}]])
    monkeypatch.setattr(library_data, "_sounds", scan)
    library = Library(tmp_path)
    assert library.listing("sounds") == [{"title": "Wind"}]
    choose_project_folder(tmp_path)
    with pytest.raises(OSError, match="Offline"):
        library.listing("sounds")
    assert library.listing("sounds") == []
    assert library.listing("sounds") == []
    assert library.listing("sounds", refresh=True) == [{"title": "Rain"}]


def test_media_lists_the_videos_and_songs_of_one_version(tmp_path, monkeypatch):
    from clipflow.live.edits.identity import revision_key
    from clipflow.live.library import footage as media
    from clipflow.live.library.footage import footage
    from clipflow.live.review import journal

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
    journal.begin(folder, "1", "prepare_audio.lines", dict(video="other.mp4", plan="output/mcp/x/preview.mp4"), 1.0)
    (tmp_path / "older.mp4").write_bytes(b"x")
    earlier = folder / "v0.mp4"
    earlier.write_bytes(b"\0\0\0\x08ftyp\0\0\0\x08moov\0\0\0\x08mdat")
    (folder / f".plan-{revision_key(earlier)}.json").write_text(json.dumps(
        dict(edit=dict(clips=[dict(clip, asset_path="older.mp4"), clip], music_path="song.mp3"))))
    resolved = []
    resolve = media._resolve

    def track(roots, name):
        resolved.append(name)
        return resolve(roots, name)

    monkeypatch.setattr(media, "_resolve", track)
    rows = footage(tmp_path, folder, None, version)
    assert resolved.count("episode.mp4") == resolved.count("song.mp3") == 1
    assert [(r["group"], r["reference"], r.get("start"), r["meta"]) for r in rows] == [
        ("Music", "song.mp3", None, "song.mp3"),
        ("In this version", "episode.mp4", 0, "episode.mp4"),
        ("Not in it", "older.mp4", 0.0, "older.mp4"), ("Not in it", "other.mp4", 0.0, "other.mp4")]
    assert not any(row["used"] for row in footage(tmp_path, folder, None, None))
