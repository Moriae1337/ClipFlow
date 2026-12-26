"""Check profile consent through the public graphics tool, including optional native renders."""

import asyncio
import json
import os
import sys
from time import monotonic
from types import SimpleNamespace

import pytest
from PIL import Image

from clipflow.agent.capabilities import get_capabilities
from clipflow.agent.mcp.server import create_server
from clipflow.core import graphics_trust, processes
from clipflow.core.workspace import Workspace

pytest.importorskip("mcp")
from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError

OPTIONS = dict(scene="input", width=128, height=96, duration_frames=3, parameters={"offset": 1})
BLENDER = """
import bpy, json, sys
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
params = dict(zip(args[::2], args[1::2]))
offset = json.loads(Path(params["--parameters"]).read_text())["offset"]
out = Path(params["--output"])
(out / "frames").mkdir(exist_ok=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = 1
s.cycles.use_denoising = False
s.render.film_transparent = True
s.render.resolution_x, s.render.resolution_y = 128, 96
s.render.resolution_percentage = int(params.get("--scale-percent", "100"))
s.frame_start, s.frame_end, s.render.fps = 1, 3, 30
cube = bpy.data.objects["Cube"]
for i in (1, 3):
    cube.location.x = (i - 2) * offset
    cube.keyframe_insert(data_path="location", frame=i)
for i in map(int, params.get("--frames", "1,2,3").split(",")):
    s.frame_set(i)
    s.render.filepath = str(out / "frames" / f"frame_{i:06d}.png")
    bpy.ops.render.render(write_still=True)
if params["--mode"] == "final":
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"))
"""
HTML = """<!doctype html><html><head><style>body{margin:0;background:transparent}</style></head>
<body><div data-composition-id="main" data-width="128" data-height="96" data-duration="0.1" data-start="0">
<div id="box" style="background:#fb3;width:38px;height:38px;position:absolute;top:22px"></div>
</div><script>
const box = document.getElementById("box");
const offset = window.__hyperframes?.getVariables?.()?.offset || 1;
box.style.left = (12 * offset) + "px";
</script></body></html>"""


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "profile/settings.json"))
    monkeypatch.delenv("CLIPFLOW_TRUSTED_SCENES", raising=False)
    prompts = []

    async def decline(self, message, schema):
        prompts.append(message)
        return SimpleNamespace(action="decline")

    monkeypatch.setattr(Context, "elicit", decline)

    return tmp_path, prompts


def new_project(profile, name="project"):
    root = profile[0] / name
    scene = root / "input"
    scene.mkdir(parents=True)
    (scene / "scene.py").write_text(BLENDER)
    (scene / "index.html").write_text(HTML)
    ws = Workspace(root)
    server = create_server(SimpleNamespace(workspace=ws))

    def call(action, **options):
        start = monotonic()
        reply = asyncio.run(server.call_tool("design_graphics", dict(action=action, options=options)))
        result = json.loads(reply[0].text)
        print(action, result.get("status"), result.get("engine"), round(monotonic() - start, 3))
        return result

    return ws, call


@pytest.mark.parametrize("engine", ["blender", "hyperframes"])
def test_live_consent_for_new_scripts_and_revocation(profile, engine, monkeypatch):
    ws, call = new_project(profile)
    prompts = profile[1]
    monkeypatch.setenv("CLIPFLOW_BLENDER_EXE", sys.executable)
    monkeypatch.setattr("clipflow.core.paths.hyperframes_paths", lambda: (ws.root / "node", ws.root / "cli.mjs"))
    runs = []

    def run(*args, **kwargs):
        runs.append(kwargs["approved_fingerprint"])
        return {"status": "rendered"}

    monkeypatch.setattr("clipflow.picture.blender.blender_revisions.run_blender_revision", run)
    monkeypatch.setattr("clipflow.picture.graphics.graphics_revisions.render_graphics_revision", run)
    options = dict(engine=engine, source_id="box", fps_num=30, **OPTIONS)
    assert call("render", **options)["reason"] == "confirmation_declined"
    assert not runs and not graphics_trust.record_path().exists()
    graphics_trust.allow()
    status = get_capabilities(ws)["features"][engine]
    assert status["all_projects_trusted"] and not status["requires_confirmation"] and not status["sandboxed"]
    if engine == "blender":
        assert not status["native_scene_requires_confirmation"]
        assert not status["live_session"]["requires_confirmation"]
    assert call("render", **options)["status"] == "rendered"
    (ws.root / "input/scene.py").write_text("print(1)")
    (ws.root / "input/index.html").write_text("<html></html>")
    assert call("render", **options)["status"] == "rendered"
    assert len(prompts) == 1 and len(set(runs)) == 2
    _, other = new_project(profile, "next-project")
    assert other("render", **options)["status"] == "rendered"
    assert len(prompts) == 1
    graphics_trust.revoke()
    assert other("render", **options)["reason"] == "confirmation_declined"
    assert get_capabilities(ws)["features"][engine]["requires_confirmation"]
    assert call("render", **options)["reason"] == "confirmation_declined"
    assert len(prompts) == len(runs) == 3


def test_untrusted_native_scene_requires_confirmation(profile, monkeypatch):
    ws, call = new_project(profile)
    prompts = profile[1]
    monkeypatch.setenv("CLIPFLOW_BLENDER_EXE", sys.executable)
    (ws.root / "manual.blend").write_bytes(b"original")
    status = get_capabilities(ws)["features"]["blender"]
    assert status["native_scene_requires_confirmation"] and status["live_session"]["requires_confirmation"]
    for action in ("scene", "open"):
        assert call(action, blend="manual.blend")["reason"] == "confirmation_declined"
    edit = call("edit", blend="manual.blend", changes=[{"object": "Title", "extrusion": 0.2}])
    assert edit["reason"] == "confirmation_declined"
    assert len(prompts) == 3


def frame_bounds(path):
    pixels = processes.check_output(["ffmpeg", "-v", "error", "-i", str(path),
                                     "-f", "rawvideo", "-pix_fmt", "rgba", "-"], timeout=10)
    size = 128 * 96 * 4
    assert len(pixels) == 3 * size
    bounds = []
    for start in range(0, len(pixels), size):
        frame = Image.frombytes("RGBA", (128, 96), pixels[start:start + size])
        assert frame.getextrema()[3] == (0, 255)
        bounds.append(frame.getbbox())
    return bounds


@pytest.mark.skipif(os.environ.get("CLIPFLOW_TEST_NATIVE_GRAPHICS") != "1", reason="Needs local graphics tools")
def test_native_render_and_revision(profile):
    prompts = profile[1]
    ws, blender = new_project(profile, "blender")
    options = dict(engine="blender", source_id="box", fps_num=30, **OPTIONS)
    assert blender("render", **options)["reason"] == "confirmation_declined"
    graphics_trust.allow()
    first = render_pair(ws, blender, "blender")
    source = ws.root / first["blend"]
    original = source.read_bytes()
    camera = blender("scene", blend=first["blend"])["camera"]
    copy = blender("edit", blend=first["blend"], changes=[{"object": camera, "lens_mm": 41}])["blend"]
    assert copy != first["blend"] and source.read_bytes() == original
    sid = blender("open", blend=copy)["session_id"]
    try:
        step = blender("step", session_id=sid, step={"action": "inspect", "object_type": "CAMERA"})
        assert any(obj["name"] == camera and obj["lens_mm"] == 41 for obj in step["inspection"]["objects"])
        frame = blender("step", session_id=sid, step={"action": "frame", "frame": 1})
        assert (ws.root / frame["media"]).is_file()
    finally:
        blender("close", session_id=sid)
    other, hyperframes = new_project(profile, "hyperframes")
    second = render_pair(other, hyperframes, "hyperframes")
    sid = blender("open", blend=copy)["session_id"]
    assert len(prompts) == 1
    graphics_trust.revoke()
    with pytest.raises(ToolError, match="Graphics trust is off"):
        blender("step", session_id=sid, step={"action": "inspect"})
    with pytest.raises(ToolError, match="expired"):
        blender("step", session_id=sid, step={"action": "inspect"})
    for action in ("scene", "open"):
        assert blender(action, blend=copy)["reason"] == "confirmation_declined"
    for call, result in ((blender, first), (hyperframes, second)):
        assert call("revise", media=result["media"], parameters={"offset": 3})["reason"] == "confirmation_declined"
    assert len(prompts) == 5


def render_pair(ws, call, engine):
    options = dict(engine=engine, source_id="box", fps_num=30, **OPTIONS)
    if engine == "blender":
        preview = call("preview", frames=[3, 1], include_images=False, **OPTIONS)
        assert preview["frames"] == [3, 1]
        with Image.open(ws.root / preview["images"][0]) as frame:
            assert frame.size == (64, 48) and frame.getextrema()[3] == (0, 255)
    first = call("render", **options)
    second = call("revise", media=first["media"], parameters={"offset": 2})
    for revision, result in enumerate([first, second], 1):
        assert result["revision"] == revision
        assert result["validation"]["timing_verified"]
        assert (ws.root / result["metadata"]).is_file()
        if engine == "blender":
            assert (ws.root / result["blend"]).stat().st_size > 1024
    assert frame_bounds(ws.root / first["media"]) != frame_bounds(ws.root / second["media"])
    return second
