"""Exercise saved Python VFX through the compact MCP and the project renderer."""

import sys
import wave
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.agent.mcp.server import create_server
from clipflow.cli import main
from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.workspace import Workspace
from clipflow.picture.effects.python import runtime
from clipflow.picture.effects.python.python_library import CustomVFXLibrary
from clipflow.picture.rendering.raster.stack_cpu import render_stack
from clipflow.sdk import audition, effect, effect_index
from tests.helpers.compact import visuals

pytest.importorskip("mcp")

SOURCE = """
from pydantic import Field
from clipflow.core.contracts.effects.custom_vfx import VFXParams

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
    ws = Workspace(root)
    with av.open(str(root / "cut.mp4"), "w") as movie:
        track = movie.add_stream("libx264", rate=30)
        track.width, track.height = 160, 90
        pixels = np.full((90, 160, 3), 60, np.uint8)
        pixels[:, 80:] = 180
        for _ in range(30):
            movie.mux(track.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        movie.mux(track.encode())
    with wave.open(str(root / "silence.wav"), "wb") as sound:
        sound.setparams((1, 2, 48000, 0, "NONE", "NONE"))
        sound.writeframes(bytes(96000))
    editor = create_server(ws)
    yield ws, partial(visuals, editor)
    runtime._shutdown()


def package(ws, code=SOURCE, *, slug="gate"):
    (ws.root / "effect.py").write_text(code)
    saved = CustomVFXLibrary(ws.root).save(
        slug, source="effect.py", preview="cut.mp4", name="Gate", description="Extract highlights"
    )
    return "python:" + saved["revision"], Path(saved["path"])


def approve(ws, key, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
        patch.setattr(sys.stdout, "isatty", lambda: True)
        patch.setattr("builtins.input", lambda prompt: "ALLOW")
        assert main(["vfx-trust", "allow", key, "--workspace", str(ws.root)]) == 0


def test_catalog_calls_pin_the_selected_revision_when_names_collide(project, monkeypatch):
    ws, call = project
    other = ws.root.parent / "other"
    other.mkdir()
    (other / "cut.mp4").write_bytes((ws.root / "cut.mp4").read_bytes())
    shared, _ = package(Workspace(other))
    CustomVFXLibrary(other).publish("gate", revision=shared.removeprefix("python:"))
    approve(ws, shared, monkeypatch)
    image = np.full((8, 8, 3), 90, np.uint8)
    assert not effect(image, "gate", workspace=ws.root).any()

    local, _ = package(ws, SOURCE.replace("0.43", "0.12"))
    approve(ws, local, monkeypatch)
    assert np.array_equal(effect(image, "gate", workspace=ws.root), image)
    cards = call("catalog", category="python", fast=True, images=False)["items"]
    assert {item["id"] for item in cards} == {shared, local}
    for item in cards:
        assert f'"{item["id"]}"' in item["python"]
        expected = image if item["id"] == local else np.zeros_like(image)
        assert np.array_equal(effect(image, item["id"], workspace=ws.root), expected)
    assert shared in effect_index(ws.root)


def test_saved_effect_named_like_builtin_is_available_by_revision(project, monkeypatch):
    ws, call = project
    key, _ = package(ws, slug="blur")
    approve(ws, key, monkeypatch)
    item, = call("catalog", category="python", fast=True, images=False)["items"]
    assert key in item["python"] and key in effect_index(ws.root)
    image = np.full((8, 8, 3), 90, np.uint8)
    assert not effect(image, key, workspace=ws.root).any()
    assert np.array_equal(effect(image, "blur", workspace=ws.root), image)


def test_fail_closed(project, monkeypatch):
    ws, call = project
    key, folder = package(ws)
    window = dict(video="cut.mp4", start_frame=2, duration_frames=6)
    with pytest.raises(ValueError, match="vfx-trust"):
        audition(ws.root, **window, candidates=[key])
    assert not runtime._workers
    approve(ws, key, monkeypatch)
    item = call("catalog", category="python", fast=True, images=False)["items"][0]
    ref = item["effect"]
    assert ref == dict(kind="python", id=key, params={})
    assert audition(ws.root, **window, candidates=[key, ref])["frames"] == 6
    with pytest.raises(ValueError, match="threshold"):
        audition(ws.root, **window, candidates=[dict(ref, params=dict(threshold=2))])
    with pytest.raises(ValueError):
        EffectStack(effects=[dict(ref, source="effect.py")])
    stack = EffectStack(effects=[ref])
    runtime.prepare_python(ws, stack, 30)
    assert "def render" not in stack.model_dump_json()
    assert not runtime.allowed(ws.root.parent, key, runtime._source(ws, key))
    warm = stack.model_copy(deep=True)
    (folder / "effect.py").write_text(SOURCE + "\n# changed")
    with pytest.raises(ValueError, match="package changed"):
        runtime.prepare_python(ws, stack, 30)
    assert main(["vfx-trust", "revoke", key, "--workspace", str(ws.root)]) == 0
    with pytest.raises(ValueError, match="vfx-trust"):
        render_stack(np.ones((8, 8, 4), np.float32), warm, 0, frame_count=5)


def test_approval_requires_interactive_external_profile(project, monkeypatch):
    ws, _ = project
    key, _ = package(ws)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    assert main(["vfx-trust", "allow", key, "--workspace", str(ws.root)]) == 1
    assert not runtime._record(ws.root, key).exists()
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(ws.root / "settings.json"))
    with pytest.raises(ValueError, match="outside"):
        runtime._record(ws.root, key)


def test_worker_rejects_invalid_pixels(project, monkeypatch):
    ws, _ = project
    key, _ = package(ws, SOURCE.replace("return out", "return out * 2"))
    approve(ws, key, monkeypatch)
    with pytest.raises(ValueError, match="Python VFX failed"):
        audition(ws.root, video="cut.mp4", start_frame=0, duration_frames=4, candidates=[key])
    assert not runtime._workers


def test_worker_denies_file_access(project, monkeypatch):
    ws, _ = project
    target = ws.root / "unexpected.txt"
    key, _ = package(ws, f"open({str(target)!r}, 'w')\n" + SOURCE)
    approve(ws, key, monkeypatch)
    with pytest.raises(ValueError, match="PermissionError"):
        audition(ws.root, video="cut.mp4", start_frame=0, duration_frames=4, candidates=[key])
    assert not target.exists()
