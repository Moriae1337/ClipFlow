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
