"""Exercise saved Python VFX through the compact MCP and the project renderer."""

import asyncio
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.agent.mcp.server import create_server
from clipflow.cli import main
from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.plans import load_project_plan
from clipflow.core.workspace import Workspace
from clipflow.editing.project.project_render import render_project
from clipflow.picture.effects.python import runtime
from clipflow.picture.effects.python.python_library import CustomVFXLibrary
from clipflow.picture.rendering.raster.stack_cpu import render_stack

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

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
    editor = create_server(SimpleNamespace(workspace=ws))

    def call(action, **options):
        reply = asyncio.run(editor.call_tool("compose_layers", dict(action=action, options=options)))
        return json.loads(reply[0].text)

    yield ws, call
    runtime._shutdown()


def package(ws, code=SOURCE):
    (ws.root / "effect.py").write_text(code)
    saved = CustomVFXLibrary(ws.root).save(
        "gate", source="effect.py", preview="cut.mp4", name="Gate", description="Extract highlights"
    )
    return "python:" + saved["revision"], Path(saved["path"])


def approve(ws, key, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
        patch.setattr(sys.stdout, "isatty", lambda: True)
        patch.setattr("builtins.input", lambda prompt: "ALLOW")
        assert main(["vfx-trust", "allow", key, "--workspace", str(ws.root)]) == 0


def test_fail_closed(project, monkeypatch):
    ws, call = project
    key, folder = package(ws)
    window = dict(video="cut.mp4", start_frame=2, duration_frames=6)
    with pytest.raises(ToolError, match="vfx-trust"):
        call("audition", **window, candidates=[key])
    assert not runtime._workers
    approve(ws, key, monkeypatch)
    item = call("catalog", category="python", fast=True, images=False)["items"][0]
    ref = item["effect"]
    assert ref == dict(kind="python", id=key, params={})
    assert call("audition", **window, candidates=[key, ref])["frames"] == 6
    saved = call("adjust", **window, layer_id="gate", effects=dict(effects=[ref]))
    preview = call("render", composition=saved["composition"], preview=dict(start_frame=0, duration_frames=10))
    import av

    with av.open(str(ws.root / preview["preview"])) as movie:
        frames = [frame.to_ndarray(format="rgb24") for frame in movie.decode(video=0)]
    assert len(frames) == 10
    for i, frame in enumerate(frames):
        assert int(frame[45, 30, 0]) == pytest.approx(0 if 2 <= i < 8 else 60, abs=5)
        assert int(frame[45, 120, 0]) == pytest.approx(180, abs=5)
    with pytest.raises(ToolError, match="threshold"):
        call("audition", **window, candidates=[dict(ref, params=dict(threshold=2))])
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
    ws, call = project
    key, _ = package(ws, SOURCE.replace("return out", "return out * 2"))
    approve(ws, key, monkeypatch)
    with pytest.raises(ToolError, match="Python VFX failed"):
        call("audition", video="cut.mp4", start_frame=0, duration_frames=4, candidates=[key])
    assert not runtime._workers


def test_worker_denies_file_access(project, monkeypatch):
    ws, call = project
    target = ws.root / "unexpected.txt"
    key, _ = package(ws, f"open({str(target)!r}, 'w')\n" + SOURCE)
    approve(ws, key, monkeypatch)
    with pytest.raises(ToolError, match="PermissionError"):
        call("audition", video="cut.mp4", start_frame=0, duration_frames=4, candidates=[key])
    assert not target.exists()


def test_batch_and_project_replay(project, monkeypatch):
    ws, call = project
    key, _ = package(ws)
    approve(ws, key, monkeypatch)
    stack = dict(effects=[dict(kind="python", id=key), dict(kind="blur", sigma=0.002)])
    clips = [
        dict(asset_path="cut.mp4", source_start=t, source_end=t + 0.5,
             timeline_start=t + 4, timeline_end=t + 4.5)
        for t in (0, 0.5)
    ]
    clips[0]["effect_stack"] = stack
    step = dict(after_clip=0, duration_frames=6, shortage="hold", outgoing=stack, incoming=stack, post=stack)
    edit = dict(music_path="silence.wav", music_start=4, music_end=5, clips=clips,
                transition_fps=30, transitions=[step])
    path = ws.root / "test.json"
    original = json.dumps(dict(edit=edit, fps=30, width=160, height=90))
    path.write_text(original)
    options = dict(plan=path.name, layer_id="gate", effects=stack)
    for target, fields, expected in [
        ("clips", dict(indices=[1]), (15, 15)),
        ("cuts", dict(indices=[0], before_frames=1, after_frames=2), (14, 3)),
        ("beats", dict(beat_times=[4.0], before_frames=2, after_frames=3), (0, 3)),
    ]:
        result = call("adjust", target=target, **options, **fields)
        layer, = load_project_plan(ws, result["plan"]).layers
        assert (layer.start_frame, layer.duration_frames) == expected
    result = call("adjust", **options, target="all_cuts", before_frames=3, after_frames=3,
                  blend_mode="screen", opacity=0.6)
    assert path.read_text() == original
    assert result["layers"] == [dict(id="gate-1", start_frame=12, duration_frames=6)]
    assert render_project(ws, result["plan"])["total"] == 30
    assert main(["vfx-trust", "revoke", key, "--workspace", str(ws.root)]) == 0
    with pytest.raises(ValueError, match="vfx-trust"):
        render_project(ws, result["plan"])
