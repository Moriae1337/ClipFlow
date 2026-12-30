"""Check cross-project reuse and passive browsing of audio source files."""

import runpy
from pathlib import Path

import numpy as np

from clipflow.core.paths import library_root
from clipflow.live.library.library_data import Library
from clipflow.live.library.library_previews import preview


def test_audio_effect_reuse(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "shared"))
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    browser = Library(second)
    assert not browser.listing("audio_effects")
    local = first / ".clipflow-library/audio-effects/soft_hit.py"
    local.parent.mkdir(parents=True)
    local.write_text("def process(samples, sample_rate, gain=0.5): return samples * gain")
    assert Library(first).listing("audio_effects")[0]["scope"] == "project"
    assert not browser.listing("audio_effects")

    shared = library_root() / "audio-effects" / local.name
    shared.parent.mkdir(parents=True)
    shared.write_bytes(local.read_bytes())
    monkeypatch.chdir(second)
    item, = browser.page("audio", group="Audio Effects")["items"]
    assert browser.page("audio_effects")["items"] == [item]
    assert item["scope"] == "personal" and Path(item["path"]) == shared
    process = runpy.run_path(item["path"])["process"]
    samples = np.array([[0.5, -0.5]], dtype=np.float32)
    np.testing.assert_array_equal(process(samples, 48000), [[0.25, -0.25]])
    shared.unlink()
    assert not browser.listing("audio_effects")


def test_listing_and_preview_never_run_modules(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "shared"))
    folder = tmp_path / ".clipflow-library/audio-effects"
    folder.mkdir(parents=True)
    for name in ("room.py", "_helper.py", "settings.json"):
        (folder / name).write_text("raise AssertionError")
    browser = Library(tmp_path)
    item, = browser.listing("audio_effects")
    assert item["title"] == "room"
    result = preview(browser, "audio_effects", item["key"], tmp_path / "preview")
    assert not result["play"] and not result["media"]
