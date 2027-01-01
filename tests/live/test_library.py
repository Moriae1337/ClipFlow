import runpy
import subprocess
from pathlib import Path

import numpy as np

import clipflow as cf
from clipflow.core import paths as asset_paths
from clipflow.core.paths import library_root
from clipflow.live.library.library_data import Library
from clipflow.live.library.library_previews import preview
from clipflow.picture.effects.custom_library import CustomVFXLibrary


def test_audio_effect_reuse(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "shared"))
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    browser = Library(second)
    local = first / ".clipflow-library/audio-effects/soft_hit.py"
    local.parent.mkdir(parents=True)
    local.write_text("def process(samples, sample_rate, gain=0.5): return samples * gain")
    assert Library(first).page("audio", group="Mine")["items"][0]["scope"] == "project"
    assert not browser.page("audio", group="Mine")["items"]

    shared = library_root() / "audio-effects" / local.name
    shared.parent.mkdir(parents=True)
    shared.write_bytes(local.read_bytes())
    monkeypatch.chdir(second)
    item, = browser.page("audio", group="Audio Effects", query="soft hit")["items"]
    assert browser.page("audio", group="Mine")["items"] == [item]
    assert item["scope"] == "personal" and Path(item["path"]) == shared
    process = runpy.run_path(item["path"])["process"]
    samples = np.array([[0.5, -0.5]], dtype=np.float32)
    np.testing.assert_array_equal(process(samples, 48000), [[0.25, -0.25]])
    shared.unlink()
    assert not browser.page("audio", group="Mine")["items"]


def test_listing_and_preview_never_run_modules(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "shared"))
    folder = tmp_path / ".clipflow-library/audio-effects"
    folder.mkdir(parents=True)
    for name in ("room.py", "_helper.py", "settings.json"):
        (folder / name).write_text("raise AssertionError")
    browser = Library(tmp_path)
    item, = browser.page("audio", group="Mine")["items"]
    assert item["title"] == "room"
    result = preview(browser, "audio_effects", item["key"], tmp_path / "preview")
    assert not result["play"] and not result["media"]


def test_processors_preserve_channels_and_timing():
    afx = cf.afx
    x = np.zeros((8000, 2), dtype=np.float32)
    x[0, 0] = 1
    for name in afx.EXAMPLES:
        process = getattr(afx, name)
        y = process(x, 8000)
        assert y.dtype == x.dtype and y.shape == x.shape and not np.any(y[:, 1])
        np.testing.assert_array_equal(y, process(x, 8000))
    assert x.sum() == x[0, 0] == 1
    assert afx.compressor(x, 8000)[0, 0] < 0.5
    assert afx.highpass(np.ones_like(x), 8000)[-1, 0] < 0.001
    assert afx.lowpass(np.ones_like(x), 8000)[-1, 0] > 0.99
    assert np.any(afx.reverb(x, 8000)[100:])
    echo = afx.delay(x, 8000, seconds=0.1, mix=0.5)
    np.testing.assert_array_equal(echo[::800, 0], [1, 0.5, 0.25, 0.125, 0, 0, 0, 0, 0, 0])


def make_package(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "personal"))
    author = tmp_path / "author"
    author.mkdir()
    (author / "fx.py").write_text("raise RuntimeError('never import')\ndef render(frame, ctx, params): return frame\n")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=160x90:d=1",
                    "-an", "-c:v", "libx264", str(author / "demo.mp4")], check=True)
    api = CustomVFXLibrary(author)
    return api, api.save("hotspots", source="fx.py", preview="demo.mp4", name="Hotspots",
                         description="Isolate bright colored highlights.", tags=["S_Hotspots", "neon"])


def test_basic_effects_are_listed(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "personal"))
    rows = Library(tmp_path).listing("effects")
    assert len([row for row in rows if row["meta"] == "basic"]) == 10


def test_shared_registry_previews_and_integrity(tmp_path, monkeypatch):
    api, local = make_package(tmp_path, monkeypatch)
    library = Library(tmp_path)
    assert not library.page("visual", "s_hotspots")["items"]
    receipt = api.publish(local["slug"], revision=local["revision"])
    row, = library.page("visual", "S_Hotspots colored")["items"]
    assert row["key"] == "python:" + receipt["revision"]
    assert row["scope"] == "personal"
    assert row["key"] in CustomVFXLibrary(tmp_path).effects()[0]
    assert Library(api.root).page("visual", "s_hotspots")["total"] == 1
    view = preview(library, "effects", row["key"], tmp_path / "previews")
    assert Path(view["image"]).is_file() and view["play"] == "video" and not view["motion"]
    assert Path(view["media"]) == Path(receipt["path"]) / "preview.mp4"
    (Path(receipt["path"]) / "effect.py").write_text("pass")
    broken = preview(library, "effects", row["key"], tmp_path / "previews")
    assert "changed" in broken["problem"] and not broken["play"]


def test_sounds_come_only_from_a_chosen_folder(tmp_path, monkeypatch, choose_project_folder):
    monkeypatch.setattr(asset_paths, "asset_directory", lambda kind: None)
    lib = Library(tmp_path)
    (tmp_path / "sfxs").mkdir()
    (tmp_path / "sfxs/wind.wav").touch()
    assert not lib.page("audio", group="Sounds")["total"]  # Only a folder the user chose is used.
    choose_project_folder(tmp_path / "sfxs")
    item, = lib.page("audio", group="Sounds")["items"]
    assert item["source"] == "sounds" and item["scope"] == "project"
