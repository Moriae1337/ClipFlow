"""Verify editable sound publication, verification and cross-project transfer."""

import numpy as np
import pytest

from clipflow import sdk
from clipflow.core.contracts.sound.sfx import SoundControls
from clipflow.sound.sfx.custom import enrich_sounds, render_pcm
from clipflow.sound.sfx.metadata import credits
from clipflow.sound.sfx.registry import LocalSFX
from tests.helpers.library import draft, load, sfx_projects

projects = pytest.fixture(sfx_projects)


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
    paths = local.paths()
    assert paths == [first["path"]]
    assert credits(local, (first["path"],))[0].tags == {"metal", "bell"}
    assert enrich_sounds(b, {"results": [{"path": paths[0]}]})["results"][0]["parameters"] == {"pitch": 125}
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


def test_local_generator_round_trip(projects):
    a, _ = projects
    original = draft(a)
    saved = sdk.save_sfx_generator(a.root, original["path"])
    assert saved["path"].startswith(".clipflow-library/sfxs/custom/")
    assert sdk.checkout_sfx_source(a.root, saved["path"])["sha256"] == original["sha256"]
