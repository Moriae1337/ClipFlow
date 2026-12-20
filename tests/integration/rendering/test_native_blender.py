"""Round-trip a local Blender installation using disposable scene files."""

import hashlib
import json
import os
import shutil
import subprocess
from fractions import Fraction

import pytest

from clipflow.application.mcp.blender_live import LiveSession, LiveStep
from clipflow.application.mcp.blender_revisions import (
    blender_fingerprint,
    prepare_blender_preview,
    run_blender_revision,
)
from clipflow.application.mcp.blender_scenes import (
    BlenderAsset,
    BlenderChange,
    execute_scene,
    prepare_scene,
    scene_fingerprint,
)
from clipflow.application.mcp.workspace import Workspace
from clipflow.infrastructure.blender_path import blender_path
from clipflow.rendering.blender import blender_command, preview_blender_graphics, render_blender_graphics

pytestmark = pytest.mark.skipif(
    not os.environ.get("CLIPFLOW_BLENDER_EXE"), reason="Set CLIPFLOW_BLENDER_EXE for native Blender tests"
)


def test_script_preview_to_live_draft(tmp_path):
    ws = Workspace(tmp_path)
    scene = tmp_path / "source"
    scene.mkdir()
    (scene / "scene.py").write_text("""
import bpy, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--output") + 1])
s = bpy.context.scene
s.frame_end = 8
s.render.engine = "CYCLES"
s.cycles.samples = 1
s.cycles.use_denoising = False
s.render.resolution_x, s.render.resolution_y = 128, 72
s.render.resolution_percentage = 100
s.render.fps = 24
bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"))
s.render.resolution_percentage = 50
s.render.filepath = str(out / "frames" / "frame_000001.png")
bpy.ops.render.render(write_still=True)
""", encoding="utf-8")
    prepared = prepare_blender_preview(ws, scene="source", width=128, height=72, duration_frames=8, frames=[1])
    preview = run_blender_revision(ws, blender_path(), prepared, trusted=True,
                                   approved_fingerprint=blender_fingerprint(ws, prepared))
    request = prepare_scene(ws, blend=preview["blend"])
    session = LiveSession(ws)
    try:
        opened = session.open(request, scene_fingerprint(ws, request))
        sid = opened["session_id"]
        pid = session.worker.process.pid
        assert opened["inspection"]["width"] == 128
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            video = session.run(sid, LiveStep(action="draft"))
            assert video["frames"] == [1, 3, 5, 7] and video["fps_num"] == 12
            assert (tmp_path / video["media"]).stat().st_size > 0
        edit = session.run(sid, LiveStep(action="edit", changes=[BlenderChange(object="Camera", lens_mm=35)]))
        assert edit["render_args"]["width"] == 128 and edit["render_args"]["duration_frames"] == 8
        assert session.worker.process.pid == pid and session.worker.process.poll() is None
        assert not list(tmp_path.rglob("*.mov"))
    finally:
        session.close()


def test_real_blender_draft_and_replay(tmp_path):
    ws = Workspace(tmp_path)
    exe = blender_path()
    original = tmp_path / "input.blend"
    create = f"""
import bpy
s = bpy.context.scene
s.frame_end = 5
s.timeline_markers.new("accent", frame=4)
s.render.resolution_x, s.render.resolution_y = 128, 72
s.render.resolution_percentage = 100
s.render.fps = 24
s.render.engine = "CYCLES"
s.cycles.samples = 1
s.cycles.use_denoising = False
s.render.film_transparent = True
bpy.ops.wm.save_as_mainfile(filepath={str(original)!r})
"""
    subprocess.run([*blender_command(exe), "--python-expr", create], check=True, timeout=60)
    digest = hashlib.sha256(original.read_bytes()).digest()

    def execute(name, **options):
        request = prepare_scene(ws, blend=name, **options)
        return execute_scene(ws, exe, request, scene_fingerprint(ws, request))

    initial = execute("input.blend", query="cube", limit=1)
    assert initial["match_count"] == 1 and initial["objects"][0]["type"] == "MESH"
    assert initial["suggested_frames"] == [1, 4, 5]
    (tmp_path / "model.obj").write_text("o Model\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    draft = execute(
        "input.blend",
        changes=[
            BlenderChange(object="Cube", scale=(0.7, 0.7, 0.7)),
            BlenderChange(object="Cube", frame=1, location=(0, 0, 0)),
            BlenderChange(object="Cube", frame=5, location=(20, 0, 0)),
        ],
        imports=[BlenderAsset(kind="model", path="model.obj")],
    )
    assert draft["inspection"]["imported_count"] == 1
    before = execute(draft["blend"], frame=1, query="cube")["objects"][0]
    after = execute(draft["blend"], frame=5, query="cube")["objects"][0]
    assert before["projected_bounds"] == "inside_frame" and before["animated"]
    assert after["projected_bounds"] != "inside_frame" and after["location"][0] == 20
    assert before["scale"][0] == pytest.approx(0.7)
    params = tmp_path / "controls.json"
    params.write_text(json.dumps(draft["preview_args"]["parameters"]))
    inputs = dict(
        executable=exe,
        script=ws.root / draft["preview_args"]["scene"] / "scene.py",
        parameters=params,
        output_root=tmp_path,
        width=128,
        height=72,
        duration_frames=5,
        trusted=True,
        require_transparency=True,
    )
    preview = preview_blender_graphics(**inputs, frames=(4, 1))
    assert preview.width == 64 and preview.images[0].name == "frame_000004.png"
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        final = render_blender_graphics(**inputs, fps=Fraction(24))
        assert final.transparent and final.movie.is_file()
        assert execute(final.scene.relative_to(ws.root).as_posix())["type_counts"]["MESH"] == 2
    assert hashlib.sha256(original.read_bytes()).digest() == digest


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="Needs FFmpeg")
def test_native_package_in_another_workspace(tmp_path, monkeypatch):
    import av
    import numpy as np

    from clipflow import sdk
    from clipflow.application.mcp.graphics_revisions import prepare_graphics_rerender
    from clipflow.infrastructure import asset_paths

    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(asset_paths, "settings_path", lambda: tmp_path / "config.json")
    (tmp_path / "a/scene").mkdir(parents=True)
    (tmp_path / "b").mkdir()
    a, b = Workspace(tmp_path / "a"), Workspace(tmp_path / "b")
    (a.root / "scene/scene.py").write_text("""
import bpy, json, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--output") + 1])
params = json.loads(Path(sys.argv[sys.argv.index("--parameters") + 1]).read_bytes())
s = bpy.context.scene
s.objects["Cube"].scale = (params["size"],) * 3
s.frame_end = 2
s.render.resolution_x, s.render.resolution_y = 128, 72
s.render.resolution_percentage = 100
s.render.fps = 24
s.render.engine = "CYCLES"
s.cycles.samples = 1
s.cycles.use_denoising = False
s.render.film_transparent = True
s.render.image_settings.color_mode = "RGBA"
s.render.filepath = "//frames/frame_######"
bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"))
bpy.ops.render.render(animation=True)
""", encoding="utf-8")

    def render(ws, request):
        return run_blender_revision(ws, blender_path(), request, trusted=True,
                                    approved_fingerprint=blender_fingerprint(ws, request))

    def area(movie):
        with av.open(str(movie)) as video:
            return np.count_nonzero(next(video.decode(video=0)).to_ndarray(format="rgba")[:, :, 3])

    options = sdk.prepare_graphics_scene(
        a.root, "scene", engine="blender", source_id="cube", parameters={"size": 0.4},
        width=128, height=72, fps=24, duration_frames=2,
    )
    options.update(fps=Fraction(options.pop("fps_num"), options.pop("fps_den")),
                   revision=1, require_transparency=True)
    original = render(a, options)
    ref = sdk.save_graphics_overlay(a.root, "cube", media=original["media"], title="Cube",
                                    description="Transparent cube", tags=["cube"], personal=True)
    before = a.visual_asset(ref).read_bytes()
    copy = sdk.checkout_overlay_source(b.root, ref)
    a.root.rename(tmp_path / "offline")
    changed = render(b, prepare_graphics_rerender(b, media=copy["media"], parameters={"size": 1.0}))
    assert changed["revision"] == 2
    assert area(b.root / changed["media"]) > area(b.root / copy["media"]) > 0
    assert b.visual_asset(ref).read_bytes() == before
