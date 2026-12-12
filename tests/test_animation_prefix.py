import shutil
import subprocess

import pytest

from clipflow.animation.interchange import prefix_option
from clipflow.animation.model import Animation
from clipflow.application.mcp import animation as api
from clipflow.application.mcp.workspace import Workspace
from clipflow.rendering.animation_video import frame_count, has_audio


def stack(*kinds):
    return Animation(video="clip.mp4", frames=6, source_start=.1, effects=[
        {"kind": k, "id": f"e{i}"} for i, k in enumerate(kinds)
    ])


def test_shortest_prefix_preserves_native_suffix():
    assert prefix_option(stack("opacity", "opacity"), "capcut", False)["editable"] == ["e1"]
    plan = stack("glow", "grade", "opacity")
    assert prefix_option(plan, "after_effects", False)["through_id"] == "e1"
    assert prefix_option(plan, "after_effects", True)["through_id"] == "e0"
    assert prefix_option(stack("invert", "glow"), "after_effects", True) is None
    assert prefix_option(stack("invert", "grade"), "after_effects", True) is None
    assert prefix_option(stack("invert", "opacity"), "fusion", False)["editable"] == ["e1"]


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Requires FFmpeg")
def test_prefix_keeps_source_and_can_export_suffix(tmp_path):
    w = Workspace(tmp_path)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=30:d=1",
                    "-f", "lavfi", "-i", "sine=duration=1", "-c:v", "libx264", str(tmp_path / "clip.mp4")],
                   check=True)
    plan = stack("opacity", "glow", "grain", "invert")
    plan = plan.model_copy(update={"effects": tuple(
        e.model_copy(update={"enabled": i != 2}) for i, e in enumerate(plan.effects)
    )})
    saved = api.save_animation(w, plan)
    path, rev = saved["path"], saved["revision"]
    assert api.export_animation(w, path, "after_effects", True)["status"] == "unsupported"
    options = api.check_animation(w, path)["prefix_options"]
    selected = next(r for r in options if r["target"] == "after_effects")
    assert selected["rendered"] == ["e0", "e1"] and selected["editable"] == ["e3"]
    assert "no alpha" in selected["warning"]
    for expected, through in [("stale", "e1"), (rev, "e2")]:
        with pytest.raises(ValueError):
            api.bake_prefix(w, path, expected, "after_effects", through, False)
    assert not list(tmp_path.rglob("base.mov"))
    full = api.preview_animation(w, path, "prores")
    baked = api.bake_prefix(w, path, rev, "after_effects", "e1", False)
    assert frame_count(w.video(full["video"])) == frame_count(w.video(baked["video"])) == 6
    assert has_audio(w.video(baked["video"]))
    rest = api.load_animation(w, baked["path"])
    assert rest.source_start == 0 and rest.effects == plan.effects[2:]
    assert api.load_animation(w, baked["original"]["path"]) == api.load_animation(w, path) == plan
    assert api.export_animation(w, baked["path"], "after_effects", False)["status"] == "written"
