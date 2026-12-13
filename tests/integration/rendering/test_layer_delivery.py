"""Check composition controls on small prepared sources."""

import subprocess
from fractions import Fraction

import av
import numpy as np
import pytest

from clipflow.application.mcp.workspace import Workspace
from clipflow.application.mcp.overlay_layers import add_overlay, preview_composition
from clipflow.application.editing.mask_registry import MaskRegistryStore
from clipflow.segmentation.revisions import MaskRevision

from clipflow.contracts.effect_stack import EffectStack
from clipflow.rendering.stack_cpu import render_stack


def test_clear_cutout_edges_preserve_default_reflection():
    image = np.zeros((2, 8, 4), np.float32)
    image[:, 1:3] = 1
    shift = {"offset_x": 0.25}
    plain = EffectStack(effects=[{"kind": "transform", **shift}])
    clear = EffectStack(effects=[{"kind": "motion_tile", "mode": "transparent", "transform": shift}])
    assert render_stack(image, plain, 0, frame_count=1)[0, 0, 3] == 1
    result = render_stack(image, clear, 0, frame_count=1)
    np.testing.assert_array_equal(result[0, :, 3], [0, 0, 0, 1, 1, 0, 0, 0])


@pytest.fixture
def workspace(tmp_path):
    for name, color, count in [("base", "blue", 8), ("top", "red", 4)]:
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=64x36:r=30000/1001",
            "-frames:v", str(count), str(tmp_path / f"{name}.mp4"),
        ], check=True)
    return Workspace(tmp_path)


def samples(ws, path, first=0, count=None):
    out = preview_composition(ws, path, first, count)
    with av.open(str(ws.root / out["preview"])) as video:
        return [int(frame.to_ndarray(format="rgb24")[18, 32, 0]) for frame in video.decode(video=0)]


def test_source_mask_follows_trim_speed_reverse_and_loop(workspace):
    store = MaskRegistryStore(workspace.root)
    track = store.storage.save(MaskRevision((np.full((36, 64), 255, np.uint8),)),
                               source_id="top.mp4", start_frame=1, fps=Fraction(30000, 1001))
    store.register("pulse", track, "manual", {})
    for speed, reverse, expected in [(1, False, [1,4,7]), (1, True, [3,6]), (0.5, True, [5,6])]:
        plan = add_overlay(workspace, video="base.mp4", layer_id="p", path="top.mp4",
                           start_frame=1, duration_frames=7, source_start_seconds=1001 / 30000,
                           loop=True, speed=speed, reverse=reverse,
                           mask={"mask_id":"pulse","time_space":"source"})
        actual = samples(workspace, plan["composition"])
        assert [i for i, value in enumerate(actual) if value > 120] == expected
        assert samples(workspace, plan["composition"], expected[-1], 1)[0] > 120


def test_group_roundtrip_child_edit_and_adjustment(workspace):
    from clipflow.application.mcp.overlay_layers import precompose, update_layer, add_adjustment
    p = add_overlay(workspace, video="base.mp4", layer_id="r", path="top.mp4",
                    start_frame=1, duration_frames=4)["composition"]
    p = add_overlay(workspace, composition=p, layer_id="s", path="top.mp4",
                    start_frame=5, duration_frames=2)["composition"]
    grouped = precompose(workspace, p, ["r","s"], "g")["composition"]
    grouped = precompose(workspace, grouped, ["g"], "nested")["composition"]
    assert samples(workspace, p) == samples(workspace, grouped)
    changed = update_layer(workspace, grouped, "r", {"opacity":0.5}, None)["composition"]
    assert 110 < samples(workspace, changed, 1, 1)[0] < 140
    op = EffectStack(effects=[{"kind":"opacity","value":0.5}])
    result = add_adjustment(workspace, grouped, "fade", op, 1, 1, None)
    assert 110 < samples(workspace, result["composition"], 1, 1)[0] < 140
    assert samples(workspace, result["composition"], 2, 1)[0] > 240


def test_adjustment_is_interpolated_once():
    from clipflow.contracts.composition import Composition
    from clipflow.rendering.composition_renderer import render_composition_frame
    plan = Composition(id="c", width=2, height=1, fps_num=30, duration_frames=1, layers=[
        dict(id="base", source_id="x", duration_frames=1),
        dict(id="a", source_id="@adjustment", duration_frames=1, adjustment=True,
             effects={"effects":[{"kind":"opacity","value":0}]}, opacity={"value":0.5},
             mask={"mask_id":"m"})])
    image = np.ones((1,2,4),np.float32)
    y = render_composition_frame(plan,0,lambda *_:image,lambda *_:np.array([[0.5,0]],np.float32),
                                 render_stack=render_stack)
    np.testing.assert_array_equal(y[0,:,0],[0.75,1])
    assert image.min()==1
