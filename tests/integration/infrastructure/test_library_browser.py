"""Exercise the desktop library with project and shared media."""

import json
import runpy

from clipflow.application.live_library import Library
from clipflow.infrastructure import asset_paths


def test_page_after_filtering(tmp_path, monkeypatch):
    monkeypatch.setattr(asset_paths, "asset_directory", lambda kind: None)
    sounds = tmp_path / "sfxs"
    sounds.mkdir()
    for i in range(303):
        (sounds / f"strike-{i}.wav").touch()
    library = Library(tmp_path)
    first = library.page("sounds", group="Recordings")
    last = library.page("sounds", group="Recordings", offset=first["limit"])
    keys = {row["key"] for row in first["items"] + last["items"]}
    assert len(keys) == 303 and len(last["items"]) == 3
    narrowed = library.page("sounds", "strike-300", offset=300)
    assert narrowed["offset"] == 0 and narrowed["total"] == 1
    assert library.page("sounds", group="Recipes")["total"] == 0


def test_personal_sounds_and_recipes(tmp_path, monkeypatch):
    from clipflow import sdk

    shared = tmp_path / "data/sfxs"
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(shared.parent))
    monkeypatch.setattr(asset_paths, "settings_path", lambda: tmp_path / "assets.json")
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


def test_registry_terms_and_controls(tmp_path):
    result = Library(tmp_path).page("effects", "perspective stretch", group="Built-in")
    warp = next(row for row in result["items"] if row["key"] == "bezier_warp")
    assert "top" in warp["controls"]


def test_visual_filters_share_one_registry(tmp_path, monkeypatch):
    from clipflow.application.live_library import browser_counts

    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "personal"))
    monkeypatch.setattr(asset_paths, "asset_directory", lambda kind: None)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "electric.png").touch()
    scene = tmp_path / "output/mcp/blender-42/v001"
    scene.mkdir(parents=True)
    (scene / "electric.mp4").touch()
    lib = Library(tmp_path)
    tabs = browser_counts(lib.counts())
    assert [t["label"] for t in tabs] == ["Media", "Visual", "Audio"]
    visual = lib.page("visual")
    assert visual["total"] == tabs[1]["count"] == len({i["key"] for i in visual["items"]})
    assert visual["groups"] == ["Effects", "Assets", "Scenes"]
    effects = lib.page("visual", group="Effects", origin="built-in")["items"]
    cuts = lib.page("visual", group="Effects", placement="transition", origin="built-in")["items"]
    shots = lib.page("visual", group="Effects", placement="shot", origin="built-in")["items"]
    assert {r["key"] for r in cuts} & {r["key"] for r in shots}
    assert all(r in effects for r in cuts + shots)
    assert {"Scenes", "Assets"} <= {r["group"] for r in lib.page("visual", "electric")["items"]}
    assert lib.page("visual", subtype="Blender", group="Scenes")["total"] == 1
    assert lib.page("visual", group="Assets", placement="overlay", origin="project")["total"] == 1
    assert not lib.page("visual", group="Assets", placement="transition")["items"]


def test_combined_media_search_and_audio_origin(tmp_path, monkeypatch):
    monkeypatch.setattr(asset_paths, "asset_directory", lambda kind: None)
    lib = Library(tmp_path)
    for name, kind in (("sources", "video"), ("music", "music")):
        lib.cache[name] = (1, [dict(key=name, title="Moon", kind=kind, meta=name)])
    assert lib.page("media", "moon")["total"] == 2
    assert lib.page("media", "moon", group="Music")["items"][0]["source"] == "music"
    (tmp_path / "sfxs").mkdir()
    (tmp_path / "sfxs/wind.wav").touch()
    assert lib.page("audio", origin="project")["items"][0]["source"] == "sounds"
    assert lib.page("audio", origin="personal")["total"] == 0
