"""Verify editable sound publication, comparison and cross-project transfer."""

import asyncio
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from clipflow import sdk
from clipflow.application.editing.custom_sfx import enrich_sounds
from clipflow.application.editing.sfx_metadata import credits
from clipflow.application.editing.sfx_recipes import (
    apply_sfx_recipe, inspect_sfx_recipe, list_sfx_recipes, save_sfx_recipe,
)
from clipflow.application.mcp.local_sfx import LocalSFX
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.custom_sfx import SoundControls
from clipflow.infrastructure import asset_paths
from clipflow.rendering.custom_sfx import render_pcm


@pytest.fixture
def projects(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(asset_paths, "settings_path", lambda: tmp_path / "assets.json")
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
        sf.write(tmp_path / name / "base.wav", np.zeros((96000, 2)), 48000)
    return Workspace(tmp_path / "first"), Workspace(tmp_path / "second")


def load(path):
    spec = importlib.util.spec_from_file_location("strike", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.render


def draft(ws, pitch=125, **kwargs):
    src = ws.root / "strike.py"
    src.write_text("""import numpy as np
def render(sample_rate, seed, pitch):
    t = np.arange(9600) / sample_rate
    return np.sin(2 * np.pi * pitch * t) * np.exp(-40 * (t - .08)**2)
""")
    return sdk.render_sfx_draft(ws.root, load(src), {"pitch": pitch}, title="Low bell",
                                description="Rounded strike", tags=["metal", "bell"], **kwargs)


@pytest.mark.parametrize("samples", [np.zeros(960), np.ones((960, 3)), np.ones(240),
                                    np.ones(480001), np.full(480, np.nan), np.zeros(960, dtype="int16")])
def test_bad_audio(samples):
    with pytest.raises(ValueError):
        render_pcm(lambda **kw: samples, SoundControls(parameters={}))


def test_stereo_and_repeatability(projects):
    a, _ = projects
    pcm = render_pcm(lambda **kw: np.ones((480, 2)), SoundControls(parameters={}, peak_db=-6))
    assert pcm.shape == (480, 2) and not pcm[[0, -1]].any() and pcm.max() <= 16423
    src = a.root / "random_sound.py"
    src.write_text("import numpy as np\ndef render(**kw): return np.random.randn(960)\n")
    with pytest.raises(ValueError, match="fixed seed"):
        sdk.render_sfx_draft(a.root, load(src), {}, title="Test", description="Test", tags=[])


def test_transfer_and_duplicates(projects):
    a, b = projects
    source = draft(a)
    assert sdk.save_sfx_generator(a.root, source["path"], personal=True, check_only=True)["status"] == "new"
    assert not (a.root.parent / "data").exists()
    first = sdk.save_sfx_generator(a.root, source["path"], personal=True)
    assert first["status"] == "saved"
    local = LocalSFX(b, ["shared:sfx"])
    assert [x["path"] for x in local.candidates()] == [first["path"]]
    assert credits(local, (first["path"],))[0].tags == {"metal", "bell"}
    assert enrich_sounds(b, {"results": local.candidates()})["results"][0]["parameters"] == {"pitch": 125}
    copy = sdk.checkout_sfx_source(b.root, first["path"])
    again = sdk.render_sfx_draft(b.root, load(b.root / copy["source"]), copy["parameters"],
                                  title="Another name", description="Another label", tags=[])
    assert again["sha256"] == source["sha256"]
    repeated = sdk.save_sfx_generator(b.root, again["path"], personal=True)
    assert repeated["status"] == "reused" and repeated["path"] == first["path"]
    near = sdk.save_sfx_generator(b.root, draft(b, peak_db=-18)["path"], personal=True, check_only=True)
    assert near["similar"][0]["path"] == first["path"]
    assert not sdk.save_sfx_generator(b.root, draft(b, 3000)["path"], personal=True, check_only=True)["similar"]


@pytest.mark.parametrize("file", ["generator.py", "manifest.json", "wav"])
def test_reject_modified_files(projects, file):
    a, _ = projects
    record = draft(a)
    wav = a.root / record["path"]
    (wav if file == "wav" else wav.parent / file).write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        sdk.save_sfx_generator(a.root, record["path"])
    with pytest.raises(ValueError):
        sdk.checkout_sfx_source(a.root, "../generator.py")


def test_adaptive_mixes_and_personal_recipe(projects):
    a, b = projects
    refs = [sdk.save_sfx_generator(a.root, draft(a, pitch)["path"], personal=True)["path"]
            for pitch in (125, 1200)]
    report = sdk.audition_sfx(a.root, "base.wav", 0, 2, 1, paths=refs, speech=[dict(start=.8, end=1.2)])
    assert [row["name"] for row in report["takes"]] == ["Original", "Dry", "Fitted 1", "Fitted 2", "Layered"]
    assert report["adaptation"]["speech_at_cue"] and report["adaptation"]["target_peak_db"] == -32
    chosen = report["takes"][-1]
    retained = save_sfx_recipe(a, "Steel", chosen["plan"], chosen["audio_lock"]["version"],
                               ["Sound 1", "Sound 2"], 1, personal=True)
    assert not list_sfx_recipes(b)["recipes"]
    assert list_sfx_recipes(b, personal=True)["recipes"][0]["recipe_id"] == retained["recipe_id"]
    assert not inspect_sfx_recipe(b, retained["recipe_id"], personal=True)["source_issues"]
    base = sdk.audition_sfx(b.root, "base.wav", 0, 2, 1, paths=[refs[0]])["takes"][0]
    placement = apply_sfx_recipe(b, base["plan"], base["audio_lock"]["version"], retained["recipe_id"],
                                 retained["recipe_version"], 1.2, personal=True)
    assert placement["added"] == ["Sound 1", "Sound 2"]
    with pytest.raises(ValueError, match="distinct"):
        sdk.audition_sfx(a.root, "base.wav", 0, 2, 1, paths=[refs[0], refs[0]])


def test_compact_round_trip(projects):
    pytest.importorskip("mcp")
    from clipflow.interfaces.mcp.compact import create_compact_server

    a, _ = projects
    server = create_compact_server(SimpleNamespace(workspace=a))

    def call(action, **options):
        response = asyncio.run(server.call_tool("design_sound", dict(action=action, options=options)))
        return json.loads(response[0].text)

    original = draft(a)
    saved = call("publish", path=original["path"])
    assert saved["path"].startswith("sfxs/custom/")
    assert call("source", path=saved["path"])["sha256"] == original["sha256"]
    result = call("compare", base="base.wav", start=0, end=2, at=1, paths=[saved["path"]])
    assert result["adaptation"]["target_peak_db"] == -26
