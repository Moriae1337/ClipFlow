"""Round-trip a local Blender installation using disposable scene files."""

import os
import shutil
from fractions import Fraction

import pytest

from clipflow.core.workspace import Workspace
from clipflow.picture.blender.blender_revisions import (
    blender_fingerprint,
    run_blender_revision,
)
from clipflow.picture.blender.executable import blender_path

pytestmark = pytest.mark.skipif(
    not os.environ.get("CLIPFLOW_BLENDER_EXE"), reason="Set CLIPFLOW_BLENDER_EXE for native Blender tests"
)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="Needs FFmpeg")
def test_native_package_in_another_workspace(tmp_path, monkeypatch):
    import av
    import numpy as np

    from clipflow import sdk
    from clipflow.picture.graphics.graphics_revisions import prepare_graphics_rerender

    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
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
