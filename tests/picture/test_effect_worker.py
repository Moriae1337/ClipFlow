import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import clipflow as cf
from clipflow.cli import main
from clipflow.picture.effects import custom_runtime as runtime

SOURCE = """
from pydantic import Field
from clipflow import VFXParams

class Params(VFXParams):
    threshold: float = Field(default=0.43, ge=0, le=1)

def render(frame, context, params):
    assert context.fps == 30
    out = frame.copy()
    out[..., :3] *= frame[..., :1] > params.threshold
    return out
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "profile" / "settings.json"))
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "library"))
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CLIPFLOW_OPEN_LIVE", "0")
    ws = cf.open_workspace(root)
    with av.open(str(root / "cut.mp4"), "w") as movie:
        track = movie.add_stream("libx264", rate=30)
        track.width, track.height = 160, 90
        pixels = np.full((90, 160, 3), 60, np.uint8)
        pixels[:, 80:] = 180
        for _ in range(30):
            movie.mux(track.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        movie.mux(track.encode())
    yield ws
    runtime._shutdown()


def package(ws, code=SOURCE, *, slug="gate"):
    (ws.root / "effect.py").write_text(code)
    saved = cf.library.CustomVFXLibrary(ws.root).save(
        slug, source="effect.py", preview="cut.mp4", name="Gate", description="Extract highlights"
    )
    return "python:" + saved["revision"], Path(saved["path"])


def approve(ws, key, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
        patch.setattr(sys.stdout, "isatty", lambda: True)
        patch.setattr("builtins.input", lambda prompt: "ALLOW")
        assert main(["vfx-trust", "allow", key, "--workspace", str(ws.root)]) == 0


def test_calls_pin_the_selected_revision_when_names_collide(project, monkeypatch):
    ws = project
    other = ws.root.parent / "other"
    other.mkdir()
    (other / "cut.mp4").write_bytes((ws.root / "cut.mp4").read_bytes())
    shared, _ = package(cf.open_workspace(other))
    cf.library.CustomVFXLibrary(other).publish("gate", revision=shared.removeprefix("python:"))
    approve(ws, shared, monkeypatch)
    image = np.full((8, 8, 3), 90, np.uint8)
    assert not cf.effect(image, "gate", workspace=ws.root).any()

    local, _ = package(ws, SOURCE.replace("0.43", "0.12"))
    approve(ws, local, monkeypatch)
    assert np.array_equal(cf.effect(image, "gate", workspace=ws.root), image)
    monkeypatch.chdir(ws.root)
    index = cf.effect_index()
    assert index == cf.effect_index(ws.root)
    assert 'cf.effect(image, "gate", frame=n, frame_count=total, threshold=0.12) - Extract highlights' in index
    assert f'"{shared}"' in index and local not in index
    assert not cf.effect(image, shared, workspace=ws.root).any()


def test_fail_closed(project, monkeypatch):
    ws = project
    image = np.full((8, 8, 3), 90, np.uint8)
    key, folder = package(ws)
    with pytest.raises(ValueError, match="vfx-trust allow"):
        cf.effect(image, key, workspace=ws.root)
    assert not runtime._workers
    approve(ws, key, monkeypatch)
    warm = runtime.bind_effect(ws.root, key, {}, 30)
    layer = np.ones((8, 8, 4), np.float32)
    assert warm(layer, 0, 5).shape == layer.shape
    assert not runtime.allowed(ws.root.parent, key, runtime._source(ws.root, key))
    (folder / "effect.py").write_text(SOURCE + "\n# changed")
    with pytest.raises(ValueError, match="package changed"):
        runtime.bind_effect(ws.root, key, {}, 30)
    assert main(["vfx-trust", "revoke", key, "--workspace", str(ws.root)]) == 0
    with pytest.raises(ValueError, match="vfx-trust"):
        warm(layer, 1, 5)


def test_approval_requires_interactive_external_profile(project, monkeypatch):
    ws = project
    key, _ = package(ws)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    assert main(["vfx-trust", "allow", key, "--workspace", str(ws.root)]) == 1
    assert not runtime._record(ws.root, key).exists()
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(ws.root / "settings.json"))
    with pytest.raises(ValueError, match="outside"):
        runtime._record(ws.root, key)


@pytest.mark.parametrize("prefix", ["", "from clipflow import open_workspace\n"])
def test_worker_denies_file_access_and_project_imports(project, monkeypatch, prefix):
    ws = project
    target = ws.root / "unexpected.txt"
    key, _ = package(ws, (prefix or f"open({str(target)!r}, 'w')\n") + SOURCE)
    approve(ws, key, monkeypatch)
    with pytest.raises(ValueError, match="PermissionError"):
        cf.effect(np.full((8, 8, 3), 200, np.uint8), key, workspace=ws.root)
    assert not target.exists()
