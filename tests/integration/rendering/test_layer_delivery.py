"""Check composition controls on small prepared sources."""

import subprocess
from fractions import Fraction

import av
import numpy as np
import pytest
from PIL import Image

from clipflow.application.editing.mask_registry import MaskRegistryStore
from clipflow.application.mcp.overlay_layers import add_overlay, preview_composition
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.composition import Composition
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.layer import VisualLayer
from clipflow.rendering.overlay_sources import sample_source_alpha
from clipflow.rendering.stack_cpu import render_stack
from clipflow.segmentation.revisions import MaskRevision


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
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color={color}:s=64x36:r=30000/1001",
                "-frames:v",
                str(count),
                str(tmp_path / f"{name}.mp4"),
            ],
            check=True,
        )
    return Workspace(tmp_path)


def samples(ws, path, first=0, count=None):
    out = preview_composition(ws, path, first, count)
    with av.open(str(ws.root / out["preview"])) as video:
        return [int(frame.to_ndarray(format="rgb24")[18, 32, 0]) for frame in video.decode(video=0)]


def test_source_alpha_excludes_canvas_padding(tmp_path):
    path = tmp_path / "logo.png"
    layer = VisualLayer(id="logo", source_id=path.name, duration_frames=24)
    plan = Composition(id="scene", width=64, height=36, fps_num=24, duration_frames=24, layers=(layer,))
    image = Image.new("RGBA", (7, 5), "white")
    image.save(path)
    assert sample_source_alpha(path, layer, plan) == (255,)
    image.putpixel((6, 4), (255, 255, 255, 0))
    image.save(path)
    assert sample_source_alpha(path, layer, plan) == (0,)


def test_source_alpha_samples_playback_order(tmp_path):
    path = tmp_path / "title.mov"
    pixels = np.full((24, 18, 32, 4), 255, np.uint8)
    pixels[8:16, :, :, 3] = 0
    pixels[16:, :, :, 3] = np.arange(10, 81, 10)[:, None, None]
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "32x18",
            "-r", "8", "-i", "pipe:0", "-c:v", "qtrle", "-pix_fmt", "argb", str(path),
        ],
        input=pixels.tobytes(),
        check=True,
    )

    def sample(duration, **timing):
        layer = VisualLayer(id="title", source_id=path.name, duration_frames=duration, **timing)
        plan = Composition(id="scene", width=32, height=18, fps_num=8, duration_frames=24, layers=(layer,))
        return sample_source_alpha(path, layer, plan)

    assert sample(8) == (255,) * 8
    assert sample(8, source_start_seconds=1) == (0,) * 8
    assert sample(1, source_start_seconds=2) == (10,)
    assert sample(12, reverse=True) == (80, 70, 50, 40, 20, 10, 0, 0)
    assert sample(4, source_start_seconds=2, speed=2) == (10, 30, 50, 70)
    assert sample(24) == (255, 255, 255, 0, 0, 10, 40, 80)
    assert sample(
        8, source_start_seconds=2, source_end_seconds=2.375, speed=0.5, reverse=True, loop=True
    ) == (30, 30, 20, 20, 10, 10, 30, 30)


def test_source_mask_follows_trim_speed_reverse_and_loop(workspace):
    store = MaskRegistryStore(workspace.root)
    track = store.storage.save(
        MaskRevision((np.full((36, 64), 255, np.uint8),)),
        source_id="top.mp4",
        start_frame=1,
        fps=Fraction(30000, 1001),
    )
    store.register("pulse", track, "manual", {})
    for speed, reverse, expected in [(1, False, [1, 4, 7]), (1, True, [3, 6]), (0.5, True, [5, 6])]:
        plan = add_overlay(
            workspace,
            video="base.mp4",
            layer_id="p",
            path="top.mp4",
            start_frame=1,
            duration_frames=7,
            source_start_seconds=1001 / 30000,
            loop=True,
            speed=speed,
            reverse=reverse,
            mask={"mask_id": "pulse", "time_space": "source"},
        )
        actual = samples(workspace, plan["composition"])
        assert [i for i, value in enumerate(actual) if value > 120] == expected
        assert samples(workspace, plan["composition"], expected[-1], 1)[0] > 120


def test_mcp_grade_is_masked_revisable_and_frame_bounded(workspace, request):
    pytest.importorskip("mcp")
    import asyncio
    import json

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.overlay_layers import inspect_composition
    from clipflow.interfaces.mcp.tools import create_server

    store = MaskRegistryStore(workspace.root)
    mask = np.zeros((36, 64), np.uint8)
    mask[:, :48] = 255
    track = store.storage.save(
        MaskRevision((mask,)), source_id="base.mp4", start_frame=2, fps=Fraction(30000, 1001)
    )
    store.register("lead", track, "manual", {})
    jobs = EditJobs(workspace)
    request.addfinalizer(jobs.close)
    server = create_server(jobs)

    async def call(name, **args):
        result = await server.call_tool(name, args)
        parts = result[0] if isinstance(result, tuple) else result
        return json.loads(parts[0].text)["composition"]

    path = asyncio.run(call("add_adjustment", video="base.mp4", layer_id="tone", start_frame=2,
                            duration_frames=1, grade={"saturation": 0}, mask={"mask_id": "lead"}))
    original = samples(workspace, path)
    assert 10 < original[2] < 35 and max(original[:2] + original[3:]) < 5
    changed = asyncio.run(call("update_layer", composition=path, layer_id="tone",
                               grade={"contrast": 0}, mask={"mask_id": "lead", "invert": True}))
    assert samples(workspace, changed)[2] < 5
    cleared = asyncio.run(call("update_layer", composition=changed, layer_id="tone", clear_grade=True))
    assert "grade" not in inspect_composition(workspace, cleared)["layers"][1]
    assert inspect_composition(workspace, path)["layers"][1]["grade"]["saturation"] == 0


def test_adjustment_curve_uses_straight_rgb_and_preserves_alpha():
    from clipflow.rendering.composition_renderer import render_composition_frame

    plan = Composition(
        id="scene", width=2, height=1, fps_num=24, duration_frames=1,
        layers=[
            dict(id="base", source_id="x", duration_frames=1),
            dict(id="lift", source_id="@adjustment", adjustment=True, duration_frames=1,
                 grade={"curves": {"master": [[0, 0], [0.25, 0.5], [1, 1]]}}),
        ],
    )
    image = np.array([[[0.125, 0, 0.5, 0.5], [0, 0, 0, 0]]], np.float32)
    result = render_composition_frame(plan, 0, lambda *_: image)
    np.testing.assert_allclose(result, [[[0.25, 0, 0.5, 0.5], [0, 0, 0, 0]]])
    assert image[0, 0, 0] == 0.125


@pytest.mark.parametrize("grade", [
    {}, {"saturation": 3}, {"exposure": float("nan")}, {"curves": {"red": [[0.2, 0], [1, 1]]}},
])
def test_invalid_grade_cannot_be_saved(grade):
    with pytest.raises(ValueError):
        VisualLayer(id="a", source_id="@adjustment", adjustment=True, duration_frames=1, grade=grade)


def test_group_roundtrip_child_edit_and_adjustment(workspace):
    from clipflow.application.mcp.overlay_layers import add_adjustment, precompose, update_layer

    p = add_overlay(
        workspace, video="base.mp4", layer_id="r", path="top.mp4", start_frame=1, duration_frames=4
    )["composition"]
    p = add_overlay(workspace, composition=p, layer_id="s", path="top.mp4", start_frame=5, duration_frames=2)[
        "composition"
    ]
    grouped = precompose(workspace, p, ["r", "s"], "g")["composition"]
    grouped = precompose(workspace, grouped, ["g"], "nested")["composition"]
    assert samples(workspace, p) == samples(workspace, grouped)
    changed = update_layer(workspace, grouped, "r", {"opacity": 0.5}, None)["composition"]
    assert 110 < samples(workspace, changed, 1, 1)[0] < 140
    op = EffectStack(effects=[{"kind": "opacity", "value": 0.5}])
    result = add_adjustment(workspace, grouped, "fade", op, 1, 1, None)
    assert 110 < samples(workspace, result["composition"], 1, 1)[0] < 140
    assert samples(workspace, result["composition"], 2, 1)[0] > 240


def test_adjustment_is_interpolated_once():
    from clipflow.rendering.composition_renderer import render_composition_frame

    plan = Composition(
        id="c",
        width=2,
        height=1,
        fps_num=30,
        duration_frames=1,
        layers=[
            dict(id="base", source_id="x", duration_frames=1),
            dict(
                id="a",
                source_id="@adjustment",
                duration_frames=1,
                adjustment=True,
                effects={"effects": [{"kind": "opacity", "value": 0}]},
                opacity={"value": 0.5},
                mask={"mask_id": "m"},
            ),
        ],
    )
    image = np.ones((1, 2, 4), np.float32)
    y = render_composition_frame(
        plan, 0, lambda *_: image, lambda *_: np.array([[0.5, 0]], np.float32), render_stack=render_stack
    )
    np.testing.assert_array_equal(y[0, :, 0], [0.75, 1])
    assert image.min() == 1


def test_mask_correction_keeps_prefix_and_undo(workspace, monkeypatch):
    from clipflow.application.mcp.layer_masks import correct, key_video
    from clipflow.segmentation.keys import KeyRecipe
    from clipflow.segmentation.sam2_backend import SamSegmenter
    from clipflow.segmentation.sam2_video import SamVideoTracker

    key_video(workspace, "top.mp4", "m", 1, 3, KeyRecipe(kind="alpha"))
    store = MaskRegistryStore(workspace.root)
    first = store.resolve("m")

    def predict(self, frame, box, *, positive, negative):
        assert positive == ((2, 3),) and negative == ((7, 9),)
        mask = np.zeros(frame.shape[:2], np.uint8)
        mask[:5] = 255
        return mask

    from clipflow.application.mcp import layer_masks

    monkeypatch.setattr(layer_masks, "_predictors", layer_masks._Predictors())
    monkeypatch.setattr(layer_masks, "_model_key", lambda model: model)
    resets = []
    monkeypatch.setattr(SamSegmenter, "reset", lambda *_: resets.append(True))
    monkeypatch.setattr(SamSegmenter, "__init__", lambda *_: None)
    monkeypatch.setattr(SamSegmenter, "segment", predict)
    monkeypatch.setattr(SamVideoTracker, "__init__", lambda *_: None)
    monkeypatch.setattr(SamVideoTracker, "track", lambda self, path, seed, **kw: enumerate([seed, seed]))
    correct(workspace, "m", 2, (0, 0, 12, 12), [(2, 3)], [(7, 9)], "fast", 1)
    assert resets == [True]
    changed = store.storage.load(store.resolve("m")).masks
    assert [int(m[-1, 0]) for m in changed] == [255, 0, 0]
    assert store.activate("m", 1) == first
    assert store.resolve("m", 2) != first


def test_final_pins_active_mask_and_preserves_timing(workspace):
    from clipflow.application.mcp.overlay_layers import render_final

    store = MaskRegistryStore(workspace.root)

    def register(value):
        revision = MaskRevision((np.full((36, 64), value, np.uint8),))
        track = store.storage.save(revision, source_id="base.mp4", start_frame=2, fps=Fraction(30000, 1001))
        store.register("selected", track, "manual", {})

    register(255)
    path = add_overlay(
        workspace,
        video="base.mp4",
        path="top.mp4",
        layer_id="p",
        start_frame=1,
        duration_frames=3,
        mask={"mask_id": "selected"},
    )["composition"]
    final = render_final(workspace, path, "ffv1", False)
    register(0)
    with av.open(str(workspace.root / final["video"])) as video:
        frames = list(video.decode(video=0))
        assert len(frames) == 8 and frames[2].to_ndarray(format="rgb24")[18, 32, 0] > 240
    assert samples(workspace, path, 2, 1)[0] < 20
    assert samples(workspace, final["composition"], 2, 1)[0] > 240


def test_final_reports_scheduled_vfx_even_when_mix_is_zero(workspace):
    from clipflow.application.mcp.overlay_layers import add_adjustment, render_final

    stack = EffectStack(effects=[{"kind": "flash", "mix": 0.0}])
    path = add_adjustment(workspace, None, "light", stack, 2, 3, None, video="base.mp4")["composition"]
    final = render_final(workspace, path, "ffv1", False)
    assert final["vfx_layers"] == [
        {"layer_id": "light", "start_frame": 2, "end_frame_exclusive": 5, "effects": ["flash"]}
    ]


def test_scheduled_vfx_respects_parent_ranges_and_disabled_layers():
    from clipflow.application.mcp.overlay_layers import _scheduled_vfx

    stack = EffectStack(effects=[{"kind": "camera_shake"}])
    child = VisualLayer(id="hit", source_id="source", duration_frames=8, effects=stack)
    group = VisualLayer(id="group", source_id="@group", start_frame=3, duration_frames=3, children=(child,))
    disabled = group.model_copy(update={"enabled": False})
    assert list(_scheduled_vfx([disabled], 0, 10)) == []
    assert list(_scheduled_vfx([group], 0, 10)) == [
        {"layer_id": "hit", "start_frame": 3, "end_frame_exclusive": 6, "effects": ["camera_shake"]}
    ]


def test_export_requires_approval_and_preserves_unsupported_recipe(workspace):
    import json

    from clipflow.application.mcp.composition_delivery import export
    from clipflow.application.mcp.overlay_layers import update_layer

    placement = {"kind": "motion_tile", "mode": "transparent", "transform": {"offset_x": 0.25}}
    path = add_overlay(
        workspace,
        video="base.mp4",
        path="top.mp4",
        layer_id="fg",
        start_frame=1,
        duration_frames=3,
        effects={"effects": [placement]},
    )["composition"]
    assert export(workspace, path, "after_effects", True, False, {})["status"] == "approximation_required"
    jsx = export(workspace, path, "after_effects", True, True, {})
    assert (workspace.root / jsx["path"]).is_file()
    changed = update_layer(workspace, path, "fg", {"despill": {}}, None)["composition"]
    assert export(workspace, changed, "after_effects", True, True, {})["status"] == "unsupported"
    meta = export(workspace, changed, "otio", True, True, {})
    doc = json.loads((workspace.root / meta["path"]).read_text())
    assert doc["metadata"]["ClipFlow"] == json.loads((workspace.root / meta["composition"]).read_text())
    assert "fg: despill" in meta["unsupported"] and not meta["baked"]


def test_mcp_correction_fields_survive_both_writers(workspace):
    pytest.importorskip("mcp")
    import asyncio
    import json
    import wave

    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.interfaces.mcp.tools import create_server

    store = MaskRegistryStore(workspace.root)
    track = store.storage.save(
        MaskRevision((np.full((36, 64), 255, np.uint8),)),
        source_id="base.mp4",
        start_frame=1,
        fps=Fraction(30000, 1001),
    )
    store.register("one", track, "manual", {})

    async def check():
        jobs = EditJobs(workspace)
        try:
            server = create_server(jobs)

            async def call(name, **kwargs):
                response = await server.call_tool(name, kwargs)
                return response[1] if isinstance(response, tuple) else json.loads(response[0].text)

            overview = await server.call_tool("inspect_mask_sequence", {"mask_id": "one"})
            assert json.loads(overview[0].text)["frames"] == [{"frame": 1, "coverage": 1.0}]
            assert overview[1].mimeType == "image/jpeg"
            controls = dict(
                mask_space="layer",
                include_mask={"mask_id": "one", "version": 1},
                exclude_mask={"mask_id": "one", "invert": True},
                despill={"strength": 0.5},
                blend_mode="screen",
                blend_strength=0.75,
            )
            a = await call(
                "add_overlay",
                video="base.mp4",
                path="top.mp4",
                start_frame=1,
                duration_frames=1,
                layer_id="fg",
                **controls,
            )

            def saved(entry):
                return json.loads((workspace.root / entry["composition"]).read_text())["layers"][1]

            assert all(k in saved(a) for k in controls)
            b = await call(
                "update_layer",
                composition=a["composition"],
                layer_id="fg",
                clear_include_mask=True,
                clear_exclude_mask=True,
                clear_despill=True,
                mask_space="canvas",
                blend_strength=1.0,
            )
            assert not (set(controls) - {"blend_mode"}) & saved(b).keys()
            c = await call("update_layer", composition=b["composition"], layer_id="fg", **controls)
            assert saved(c) == saved(a)

            args = {"layer_id": "fg", "source": "base.mp4"}
            replaced = await call("replace_layer_source", composition=c["composition"], **args)
            assert saved(replaced)["source_id"] == "base.mp4"
            assert saved(c)["source_id"] == "top.mp4"
            assert replaced["revision"] != c["revision"]

            with wave.open(str(workspace.root / "silence.wav"), "wb") as audio:
                audio.setparams((1, 2, 8000, 0, "NONE", ""))
                audio.writeframes(bytes(4000))
            project = {
                "width": 64,
                "height": 36,
                "edit": {
                    "music_path": "silence.wav",
                    "music_start": 0,
                    "music_end": 0.25,
                    "clips": [dict(asset_path="base.mp4", source_start=0, source_end=0.25,
                                   timeline_start=0, timeline_end=0.25)],
                },
                "layers": [saved(b)],
            }
            original = workspace.root / "project.json"
            original.write_text(json.dumps(project), encoding="utf-8")
            revision = await call("replace_layer_source", plan=original.name, **args)
            updated = json.loads((workspace.root / revision["plan"]).read_bytes())
            assert updated["layers"] == [{**saved(b), "source_id": "base.mp4"}]
            assert json.loads(original.read_bytes()) == project

            runs = workspace.root / "output" / "mcp"
            before = set(runs.iterdir())
            for targets in ({}, {"plan": original.name, "composition": c["composition"]}):
                with pytest.raises(ToolError, match="exactly one of composition and plan"):
                    await call("replace_layer_source", **targets, **args)
            assert set(runs.iterdir()) == before

            Image.new("RGBA", (16, 16), (255, 0, 0, 128)).save(workspace.root / "half.png")
            for key, path in (("composition", b["composition"]), ("plan", original.name)):
                half = await call("replace_layer_source", layer_id="fg", source="half.png", **{key: path})
                target = {key: half[key], **args}
                before = set(runs.iterdir())
                with pytest.raises(ToolError, match="lose transparency"):
                    await call("replace_layer_source", **target)
                with pytest.raises(ToolError, match="allow_alpha_loss"):
                    await call("replace_layer_source", allow_alpha_loss="true", **target)
                assert set(runs.iterdir()) == before
                accepted = await call("replace_layer_source", allow_alpha_loss=True, **target)
                assert accepted[key] != half[key]
                assert json.loads((workspace.root / half[key]).read_bytes())["layers"][-1]["source_id"] == "half.png"

            tracked = await call(
                "update_layer", composition=replaced["composition"], layer_id="fg",
                mask={"mask_id": "one", "time_space": "source"},
            )
            with pytest.raises(ToolError, match="Mask source mismatch"):
                await call(
                    "replace_layer_source", composition=tracked["composition"], layer_id="fg",
                    source="top.mp4", allow_alpha_loss=True,
                )
        finally:
            jobs.close()

    asyncio.run(check())


def test_compare_masks_on_absolute_grid(workspace):
    from clipflow.application.mcp.layer_masks import inspect_sequence

    store = MaskRegistryStore(workspace.root)
    original = np.zeros((36, 64), np.uint8)
    original[:, :24] = 255
    changed = original.copy()
    changed[:, :8] = 200
    changed[:, 28:30] = 127
    for start, seq in [(1, (original,) * 3), (1, (original, changed, original)), (0, (original,))]:
        entry = store.storage.save(
            MaskRevision(seq), source_id="base.mp4", start_frame=start, fps=Fraction(30000, 1001)
        )
        store.register("subject", entry, "manual", {})
    info, data = inspect_sequence(workspace, "subject", 2, 1, frames=[3, 2], video="base.mp4")
    with pytest.raises(ValueError, match="different video"):
        inspect_sequence(workspace, "subject", 2, frames=[3], video="top.mp4")
    assert data.startswith(bytes.fromhex("ffd8"))
    assert [x["frame"] for x in info["frames"]] == [2, 3]
    assert info["frames"][0]["lost_px"] == 288
    assert info["frames"][0]["added_px"] == 72
    assert info["frames"][1]["lost_px"] == 0
    with pytest.raises(ValueError):
        inspect_sequence(workspace, "subject", 3, 1)
    with pytest.raises(ValueError):
        inspect_sequence(workspace, "subject", 1, frames=[0])
    assert store.resolve("subject") == entry


def test_auto_review_spots_transient_mask_changes():
    from clipflow.segmentation.review import select_frames

    m = np.zeros((90, 160), np.uint8)
    m[10:80, 20:110] = 255
    seq = [m] * 16
    seq[3] = np.zeros_like(m)
    seq[11] = m.copy()
    seq[11][3:6, 122:125] = 255
    assert select_frames(iter(seq), 5) == [0, 3, 8, 11, 15]
    assert select_frames([m], 5) == [0]
    assert select_frames([m] * 4, 1, comparison=[m, m, m, seq[3]]) == [3]


def test_predictor_reuse_is_bounded_and_failure_discards_state(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from clipflow.application.mcp import layer_masks as lm
    from clipflow.segmentation import sam2_backend as backend

    weights = tmp_path / "tiny.pt"
    weights.write_bytes(b"A")
    monkeypatch.delenv("CLIPFLOW_SAM_CACHE", raising=False)
    monkeypatch.setattr(lm, "_predictors", lm._Predictors())
    monkeypatch.setattr(backend, "resolve_model", lambda model: ("config", weights, "cpu", []))
    construct = Mock(side_effect=lambda model: object())
    monkeypatch.setattr(backend, "SamSegmenter", construct)
    for preset in ("fast", "fast", "balanced"):
        with lm._session(preset) as pair:
            assert pair.video is None
    assert construct.call_count == 2
    weights.write_bytes(b"BB")
    with pytest.raises(RuntimeError):
        with lm._session("balanced"):
            raise RuntimeError("Failed inference")
    assert construct.call_count == 3 and lm._predictors.image is None
    monkeypatch.setenv("CLIPFLOW_SAM_CACHE", "0")
    with lm._session("fast"):
        pass
    assert lm._predictors.image is None
