"""Exercise registry discovery, sheet generation and real-video comparison through compact MCP."""

import asyncio
import base64
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.application.editing import vfx_catalog as ranking
from clipflow.application.mcp.vfx import catalog
from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.mcp.compact import create_compact_server

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


@pytest.fixture(autouse=True)
def isolated_visual_library(tmp_path, monkeypatch):
    """Keep exact catalog counts independent of the user's saved media and effects."""
    from clipflow.infrastructure import asset_paths

    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "library"))
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CLIPFLOW_SEARCH_SESSION", raising=False)
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    monkeypatch.setattr(asset_paths, "settings_path", lambda: tmp_path / "settings" / "assets.json")


@pytest.fixture
def editor(tmp_path):
    from clipflow.application.mcp.overlay_layers import add_overlay

    workspace = Workspace(tmp_path)
    return create_compact_server(
        SimpleNamespace(workspace=workspace, add_overlay=partial(add_overlay, workspace))
    )


def call(editor, action, **options):
    reply = asyncio.run(editor.call_tool("compose_layers", dict(action=action, options=options)))
    return json.loads(reply[0].text), [base64.b64decode(p.data) for p in reply if p.type == "image"]


def test_hybrid_exact_used_and_unavailable(monkeypatch):
    cards = [ranking.Card(k, "stack", "stack", k) for k in ("glow", "bloom", "rgb_split")]
    monkeypatch.setattr(ranking, "semantic", lambda *_: [1, 2])
    monkeypatch.setattr(ranking, "lexical", lambda *_: [0, 1])
    assert ranking.rank(cards, "halo") == ([cards[1], cards[0], cards[2]], "hybrid")
    assert ranking.rank(cards, "rgb_split", used=["rgb_split"])[0][0] == cards[2]
    assert ranking.rank(cards, "halo", used=["glow"])[0][-1] == cards[0]

    def missing(*args):
        raise OSError("No weights")

    monkeypatch.setattr(ranking, "semantic", missing)
    assert ranking.rank(cards, "halo") == ([cards[0], cards[1]], "bm25")


def test_discovery(editor, monkeypatch):
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    result, images = call(editor, "catalog", intent="echo", limit=2)
    assert result["items"][0]["id"] == "echo" and images[0].startswith(b"\xff\xd8")
    alias, _ = call(editor, "catalog", query="echo", limit=2, images=False)
    assert alias["items"] == result["items"]
    with pytest.raises(ToolError, match="one of intent or query"):
        call(editor, "catalog", intent="echo", query="trails")
    result, images = call(editor, "catalog", category="transition", images=False, page=2, limit=4)
    assert result["total"] == 56 and result["next_page"] == 3 and not images
    with pytest.raises(ToolError):
        call(editor, "catalog", limit=9)
    with pytest.raises(ToolError):
        call(editor, "catalog", category="missing")


def test_all_cards_render(tmp_path):
    ids = []
    for page in range(1, 19):
        data = catalog(Workspace(tmp_path), page=page, limit=8)
        assert data["sheets"][0].startswith(b"\xff\xd8")
        ids.extend(row["id"] for row in data["items"])
    assert len(ids) == len(set(ids)) == 140
    assert data["next_page"] is None


def video(tmp_path):
    av = pytest.importorskip("av")
    with av.open(str(tmp_path / "cut.mp4"), "w") as f:
        track = f.add_stream("libx264", rate=30)
        track.width, track.height = 160, 90
        for i in range(40):
            frame = np.zeros((90, 160, 3), np.uint8)
            frame[12:70, i * 3 : i * 3 + 30, 0 if i < 20 else 2] = 240
            f.mux(track.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        f.mux(track.encode())


def test_adaptive_trial_replays_in_sdk_and_mcp(editor, tmp_path):
    from PIL import Image
    from clipflow import sdk

    video(tmp_path)
    Image.new("RGBA", (160, 90), (0, 255, 0, 255)).save(tmp_path / "upper.png")
    args = dict(video="cut.mp4", start_frame=0, duration_frames=5, candidates=["blend:normal"],
                overlay=dict(path="upper.png", opacity=1), adapt=dict(position=[.5, .75], scale=.4))
    result, sheets = call(editor, "audition", **args)
    assert sdk.audition(tmp_path, **args) == dict(result, sheets=sheets)
    fit = result["adaptation"]
    assert fit["status"] == "placement_only" and fit["fitted_item"] == 2
    settings = result["items"][1]["settings"]
    assert call(editor, "add", **settings)[0]["composition"]
    script = sdk.EditSources.script_directory(tmp_path, "demo") / "edit.py"
    script.write_text("pass\n")
    recorder = sdk.EditSources(tmp_path, script, fps=30)
    with recorder.overlay(**fit["sdk"]) as apply:
        frame = apply(np.zeros((90, 160, 3), np.uint8), 0)
        assert not frame[:40].any()
        assert frame[65, 80, 1] == 255
    with pytest.raises(ValueError, match="normalized"):
        sdk.audition(tmp_path, **dict(args, adapt={"position": [1.5, 0]}))


def test_adapt_once_and_fallback(editor, tmp_path, monkeypatch):
    from PIL import Image
    from clipflow.application.mcp import adaptive_trial, vfx

    video(tmp_path)
    for name, color in [("upper", "red"), ("changed", "blue")]:
        Image.new("RGBA", (160, 90), color).save(tmp_path / (name + ".png"))
    monkeypatch.setattr(vfx, "audition_controls", lambda *a: dict(editable="hyperframes"))
    args = dict(video="cut.mp4", start_frame=0, duration_frames=5,
                candidates=["zoom_blur", "blend:normal"], combine=True,
                overlay=dict(path="upper.png"), adapt=dict(parameters={"title": "New"}))
    denied = call(editor, "audition", **args)[0]["adaptation"]
    assert denied["status"] == "placement_only" and "trusted" in denied["reason"]
    calls = []

    def render(ws, path, parameters, grants):
        calls.append((path, parameters))
        return dict(status="rendered", media="changed.png")

    monkeypatch.setattr(adaptive_trial, "render_variant", render)
    data, _ = call(editor, "audition", **args)
    assert calls == [("upper.png", {"title": "New"})]
    assert data["adaptation"]["fitted_item"] == 5
    assert data["items"][2]["components"] == [1, 2]
    assert data["items"][3]["settings"]["path"] == data["adaptation"]["sdk"]["path"] == "changed.png"
    del args["adapt"]
    auto, _ = call(editor, "audition", **args)
    assert auto["adaptation"]["fitted_item"] == 4 and len(calls) == 1


def test_real_cut_and_replay(editor, tmp_path):
    import av

    video(tmp_path)
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12)
    original = (tmp_path / "cut.mp4").read_bytes()
    stack = dict(effects=[dict(kind="zoom_blur", amount=0.23), dict(kind="edge_glow")])
    data, images = call(
        editor,
        "audition",
        **args,
        cut_frame=20,
        candidates=["recipe:whip_pan", "echo", stack],
        movie=True,
    )
    assert images and data["items"][0]["preview_handles"] == "hold"
    assert data["items"][0]["required_at_cut"] == dict(left_tail=6, right_head=6)
    assert all(r["max_rgb_delta"] > 0 for r in data["items"])
    assert data["sample_frames"][0] == 14 and data["sample_frames"][-1] == 25
    with av.open(str(tmp_path / data["comparison"])) as stream:
        assert not stream.streams.audio and stream.streams.video[0].height == 360
        assert len(list(stream.decode(video=0))) == 12
    settings = data["items"][2]["settings"]
    assert settings == stack
    applied, _ = call(editor, "adjust", **args, effects=settings, layer_id="punch")
    assert applied
    assert (tmp_path / "cut.mp4").read_bytes() == original


def test_asymmetric_window_preserves_cut(editor, tmp_path):
    video(tmp_path)
    data, _ = call(
        editor,
        "audition",
        video="cut.mp4",
        start_frame=16,
        duration_frames=10,
        cut_frame=20,
        candidates=["recipe:impact", "echo"],
        images=False,
    )
    impact, echo = data["items"]
    assert impact["settings"]["frames"] == impact["fitted_to_frames"] == 9
    assert impact["start_frame"] == 16 and echo["frames"] == 10
    assert data["sample_frames"][-1] == 25


def test_saved_and_invalid(editor, tmp_path):
    video(tmp_path)
    saved, _ = call(
        editor, "save_recipe", name="warm fade", fps=30, frames=8, stack={"effects": [{"kind": "bloom"}]}
    )
    result, _ = call(editor, "catalog", category="custom")
    assert result["items"][0]["id"] == saved["id"]
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12)
    result, _ = call(editor, "audition", **args, candidates=[saved["id"]], cut_frame=20)
    assert result["items"][0]["frames"] == 8 and result["items"][0]["start_frame"] == 16
    for change in [
        dict(candidates=[]),
        dict(candidates=["missing"]),
        dict(candidates=["recipe:shake_cut"]),
        dict(start_frame=36),
        dict(video="../outside.mp4"),
        dict(cut_frame=1),
        dict(duration_frames=61),
    ]:
        with pytest.raises(ToolError):
            call(editor, "audition", **{**args, "candidates": ["echo"], **change})


def test_blend_selection_and_application(editor, tmp_path):
    video(tmp_path)
    page, _ = call(editor, "catalog", category="blend", limit=8)
    assert page["total"] == 9
    assert {"blend:screen", "blend:overlay"} <= {x["id"] for x in page["items"]}
    args = dict(
        video="cut.mp4",
        start_frame=4,
        duration_frames=10,
        candidates=["blend:screen", "blend:overlay", "blend:soft_light"],
    )
    overlay = dict(path="cut.mp4", source_start_seconds=0.8, opacity=0.6)
    result, images = call(editor, "audition", **args, overlay=overlay)
    assert images
    assert [item["id"] for item in result["items"]] == args["candidates"]
    screen = result["items"][0]
    assert screen["max_rgb_delta"] > result["items"][1]["max_rgb_delta"]
    assert screen["settings"]["source_start_seconds"] == 0.8
    assert screen["settings"]["blend_mode"] == "screen"
    assert screen["settings"]["opacity"] == 0.6
    applied, _ = call(editor, screen["action"], **screen["settings"])
    layer = json.loads((tmp_path / applied["composition"]).read_bytes())["layers"][-1]
    assert layer["blend_mode"] == "screen" and layer["source_start_seconds"] == 0.8
    assert layer["opacity"]["value"] == 0.6 and layer["start_frame"] == 4
    with pytest.raises(ToolError, match="need overlay"):
        call(editor, "audition", **args)
    with pytest.raises(ToolError):
        call(editor, "audition", **args, overlay=dict(path="../other.mp4"))
    with pytest.raises(ToolError):
        call(editor, "audition", **args, overlay=dict(path="cut.mp4", opacity=2))
    with pytest.raises(ToolError):
        call(editor, "audition", **args, overlay=dict(path="cut.mp4", source_start_seconds=2))


def _pulse(path, peak, *, alpha=True):
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("png", rate=30)
        stream.width, stream.height, stream.pix_fmt = 160, 90, "rgba"
        for i in range(30):
            frame = np.zeros((90, 160, 4), np.uint8)
            frame[..., 3] = 255 if not alpha or i == peak else 0
            frame[..., 0] = 255 if alpha or i == peak else 0
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgba")))
        container.mux(stream.encode())


def test_sdk_overlay_and_mcp_match_at_peak(editor, tmp_path):
    from clipflow.sdk import EditSources

    video(tmp_path)
    _pulse(tmp_path / "data/overlays/pulse.mov", 18)
    ref = "shared:overlays/pulse.mov"
    args = dict(video="cut.mp4", start_frame=5, duration_frames=9, candidates=["blend:normal"])
    data, _ = call(editor, "audition", **args, overlay=dict(path=ref, peak_frame=8))
    settings = data["items"][0]["settings"]
    assert settings["source_start_seconds"] == pytest.approx(15 / 30)
    script = EditSources.script_directory(tmp_path, "test") / "edit.py"
    script.write_text("pass\n")
    recorder = EditSources(tmp_path, script, fps=30)
    base = np.zeros((90, 160, 3), np.uint8)
    with recorder.overlay(ref, 5, 9, peak_frame=8) as draw:
        assert draw(base, 4) is base
        assert not recorder.cues
        pixels = [draw(base, f) for f in range(5, 14)]
        assert draw.path == settings["path"]
        assert draw.source_start_seconds == settings["source_start_seconds"]
        assert draw(base, 14) is base
        with pytest.raises(ValueError, match="increasing"):
            draw(base, 13)
    assert len(recorder.cues) == 1
    assert pixels[3][0, 0].tolist() == [0, 0, 128]
    assert not any(p.any() for i, p in enumerate(pixels) if i != 3)
    assert not base.any()
    with pytest.raises(RuntimeError, match="context"):
        draw(base, 7)
    manual, _ = call(editor, "audition", **args, overlay=dict(path=ref, source_start_seconds=0))
    assert manual["items"][0]["settings"]["source_start_seconds"] == 0
    with pytest.raises(ToolError, match="peak_frame"):
        call(editor, "audition", **args, overlay=dict(path=ref, peak_frame=14))


def test_overlay_profile_clamps_caches_and_respects_blending(tmp_path):
    from fractions import Fraction

    from clipflow.application.mcp.overlay_timing import _profile, source_offset

    path = tmp_path / "pulse.mov"
    _pulse(path, 29, alpha=False)
    rate = Fraction(24)
    assert source_offset(path, "normal", rate, 6, 3) == 0
    assert source_offset(path, "screen", rate, 6, 3) == pytest.approx(0.75)
    hits = _profile.cache_info().hits
    assert source_offset(path, "screen", rate, 6, 0) == pytest.approx(0.75)
    assert _profile.cache_info().hits == hits + 1
    _pulse(path, 0, alpha=False)
    assert source_offset(path, "screen", rate, 6, 3) == 0


def test_two_videos_and_animated_opacity(editor, tmp_path):
    video(tmp_path)
    (tmp_path / "second.mp4").write_bytes((tmp_path / "cut.mp4").read_bytes())
    opacity = {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 1}]}
    result, _ = call(
        editor,
        "audition",
        video="cut.mp4",
        start_frame=0,
        duration_frames=8,
        candidates=["blend:normal", "echo"],
        overlay=dict(path="second.mp4", opacity=opacity, source_start_seconds=0.8),
    )
    assert result["items"][0]["settings"]["opacity"]["keys"][0]["value"] == 0
    assert result["items"][0]["settings"]["path"] == "second.mp4"
    assert result["items"][0]["max_rgb_delta"] > 0
    assert result["items"][1]["route"] == "temporal"


def test_personal_visual_across_projects(editor, tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "library"))
    saved, _ = call(editor, "save_recipe", name="Quiet dusk", fps=30, frames=8,
                    stack={"effects": [{"kind": "bloom"}]})
    other = tmp_path / "other"
    other.mkdir()
    video(other)
    second = create_compact_server(SimpleNamespace(workspace=Workspace(other)))
    assert not call(second, "recipes")[0]["recipes"]
    request = dict(recipe_id=saved["id"], description="Soft highlights in the distance", tags=["lantern"])
    assert not call(editor, "publish_recipe", **request)[0]["reused"]
    assert call(editor, "publish_recipe", **request)[0]["reused"]
    assert len(call(editor, "recipes")[0]["recipes"]) == 1
    with pytest.raises(ToolError, match="different metadata"):
        call(editor, "publish_recipe", **dict(request, tags=[]))
    result, sheets = call(second, "catalog", intent="lantern", category="custom")
    assert sheets and result["items"][0]["id"] == saved["id"]
    assert result["items"][0]["scope"] == "personal"
    assert result["items"][0]["placements"] == ["shot", "transition"]
    shot, _ = call(second, "audition", video="cut.mp4", start_frame=14, duration_frames=12,
                   candidates=[saved["id"]], images=False)
    assert shot["items"][0]["route"] == "stack"
    assert shot["items"][0]["settings"]["effects"][0]["kind"] == "bloom"
    preview, _ = call(second, "audition", video="cut.mp4", start_frame=14, duration_frames=12,
                      candidates=[saved["id"]], cut_frame=20)
    assert preview["items"][0]["frames"] == 8
    copy, _ = call(second, "save_recipe", name="Alias", fps=30, frames=8, stack={"effects": [{"kind": "bloom"}]})
    assert copy["id"] == saved["id"] and copy["duplicate_check"]["status"] == "reused"
    assert (other / copy["path"]).is_file()
    path = next((tmp_path / "library/effects/vfx/recipes").glob("*.json"))
    legacy = path.parent.parent / path.name
    path.rename(legacy)
    assert call(editor, "publish_recipe", **request)[0]["reused"]
    assert not path.exists()
    assert call(second, "recipes")[0]["recipes"][0]["id"] == saved["id"]
    path = legacy
    path.write_bytes(b"{}")
    assert call(second, "catalog", images=False)[0]["invalid_custom"] == 1


def test_extract_project_stack(editor, tmp_path):
    plan = dict(edit=dict(music_path="unused.wav", music_end=10), adjustments=[dict(start=160, end=165, gamma=1.2)])
    hit = dict(id="hit", source_id="@adjustment", adjustment=True, start_frame=163, duration_frames=10,
               effects=dict(effects=[dict(kind="camera_shake"), dict(kind="bloom")]))
    plan["layers"] = [hit, dict(hit, id="off", enabled=False), dict(hit, id="graded", grade=dict(exposure=1))]
    path = tmp_path / "cut.json"
    path.write_text(json.dumps(plan))
    info, _ = call(editor, "effects_at", plan="cut.json", seconds=6.8)
    assert info["frame"] == 163 and info["adjustment_indices"] == [0]
    assert [r["layer_id"] for r in info["layers"]] == ["hit", "graded"]
    assert [r["extractable"] for r in info["layers"]] == [True, False]
    assert not (tmp_path / ".clipflow-recipes").exists()
    for frame in (162, 173):
        assert not call(editor, "effects_at", plan="cut.json", frame=frame)[0]["layers"]
    assert call(editor, "effects_at", plan="cut.json", frame=172)[0]["layers"]
    args = dict(plan="cut.json", frame=163, revision=info["revision"], name="Punch")
    with pytest.raises(ToolError, match="omit"):
        call(editor, "extract_recipe", layer_id="graded", **args)
    saved, _ = call(editor, "extract_recipe", layer_id="hit", **args)
    assert saved["frames"] == 10 and saved["fps"] == 24
    snapshot = json.loads((tmp_path / saved["path"]).read_bytes())
    assert [e["kind"] for e in snapshot["transition"]["post"]["effects"]] == ["camera_shake", "bloom"]
    hit["duration_frames"] = 12
    path.write_text(json.dumps(plan))
    with pytest.raises(ToolError, match="Project changed"):
        call(editor, "extract_recipe", layer_id="hit", **args)
    with pytest.raises(ToolError, match="either"):
        call(editor, "effects_at", plan="cut.json", seconds=1, frame=2)


def test_vfx_placement_filters_and_requirements(editor):
    def browse(placement):
        rows = {}
        page = 1
        while page:
            data, _ = call(editor, "catalog", placement=placement, images=False, limit=8, page=page)
            for row in data["items"]:
                assert row["engine"] == "native" and placement in row["placements"]
                assert row["id"] not in rows
                rows[row["id"]] = row
            page = data["next_page"]
        return rows

    shots, cuts, overlays = map(browse, ("shot", "transition", "overlay"))
    assert len(shots.keys() | cuts.keys() | overlays.keys()) == 140
    assert len(shots.keys() & cuts.keys()) == 14
    assert cuts["recipe:impact"]["placements"] == ["shot", "transition"]
    assert cuts["recipe:shake_cut"]["requires"] == ["frame", "cut_frame"]
    assert cuts["recipe:linear_wipe"]["requires"] == ["frame", "second_frame", "cut_frame"]
    assert "recipe:linear_wipe" not in shots
    assert "frame_history" in shots["echo"]["requires"]
    assert "frame_history" in shots["builtin:ghosting"]["requires"]
    assert "frame_history" not in shots["strobe_light"]["requires"]
    assert overlays["blend:screen"]["requires"] == ["frame", "overlay"]
    with pytest.raises(ToolError):
        call(editor, "catalog", placement="bad")


def test_same_recipe_on_shot_and_cut(editor, tmp_path):
    video(tmp_path)
    key = "recipe:impact"
    data, images = call(editor, "catalog", category="transition", placement="shot", limit=1)
    assert data["total"] == 14 and images
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12, candidates=[key])
    shot, shot_images = call(editor, "audition", **args)
    cut, cut_images = call(editor, "audition", **args, cut_frame=20)
    stack, transition = shot["items"][0], cut["items"][0]
    assert stack["id"] == transition["id"] == key
    assert stack["route"] == "stack" and transition["route"] == "transition"
    assert transition["settings"]["after_clip"] == 0
    assert stack["settings"]["effects"][0]["kind"] == "camera_shake"
    assert shot_images == cut_images and shot_images
    applied, _ = call(editor, "adjust", video="cut.mp4", start_frame=stack["start_frame"],
                      duration_frames=stack["frames"], effects=stack["settings"], layer_id="punch")
    assert applied["composition"]
    for name in ("recipe:shake_cut", "recipe:linear_wipe"):
        with pytest.raises(ToolError, match="cut_frame"):
            call(editor, "audition", **dict(args, candidates=[name]))


def test_short_recipe_preserves_placement_anchor(editor, tmp_path):
    video(tmp_path)
    args = dict(video="cut.mp4", start_frame=8, duration_frames=24, candidates=["recipe:flash"])
    shot, _ = call(editor, "audition", **args)
    join, _ = call(editor, "audition", **args, cut_frame=20)
    assert shot["items"][0]["start_frame"] == 8
    assert join["items"][0]["start_frame"] == 14
    assert shot["items"][0]["frames"] == join["items"][0]["frames"] == 12
    matched = dict(args, start_frame=14, duration_frames=12)
    assert call(editor, "audition", **matched)[1] == call(editor, "audition", **matched, cut_frame=20)[1]


def test_detach_transition_and_reapply(editor, tmp_path):
    project = tmp_path / "series.json"
    source, _ = call(editor, "recipe", recipe_id="recipe:whip_pan", frames=12, after_clip=0)
    step = dict(source["transition"], beat_time=1.1, left_tail=9, right_head=3)
    clips = [dict(asset_path="shot.mp4", source_start=1, source_end=2,
                  timeline_start=i, timeline_end=i+1) for i in range(2)]
    plan = dict(fps=30, edit=dict(music_path="silence.wav", music_end=2, clips=clips,
                                 transition_fps=30, transitions=[step]))
    project.write_text(json.dumps(plan))
    args = dict(plan=project.name)
    for frame in (26, 39):
        assert not call(editor, "effects_at", **args, frame=frame)[0]["transitions"]
    info, _ = call(editor, "effects_at", **args, seconds=1.0)
    (tmp_path / "preview.edit_plan.json").write_text(json.dumps(plan["edit"]))
    archived, _ = call(editor, "effects_at", plan="preview.edit_plan.json", frame=30)
    assert archived["transitions"] == info["transitions"]
    join, = info["transitions"]
    assert (join["start_frame"], join["cut_frame"], join["composite"]) == (27, 30, "slide")
    assert join["extractable"] and join["effects"]["post"] == ["directional_blur"]
    target = dict(args, revision=info["revision"], frame=38, after_clip=0, name="Slide")
    saved, _ = call(editor, "extract_recipe", **target)
    payload = json.loads((tmp_path / saved["path"]).read_bytes())["transition"]
    assert not {"after_clip", "left_tail", "right_head", "beat_time", "shortage"}.intersection(payload)
    replay, _ = call(editor, "recipe", recipe_id=saved["id"], after_clip=4, frames=12)
    assert replay["transition"] == dict(source["transition"], after_clip=4)
    assert replay["required_at_cut"] == dict(left_tail=6, right_head=6)
    with pytest.raises(ToolError, match="active transition"):
        call(editor, "extract_recipe", **dict(target, frame=39))
    with pytest.raises(ToolError, match="either"):
        call(editor, "extract_recipe", **target, layer_id="hit")
    step["beat_time"] = 1
    step["right_head"] = 6
    project.write_text(json.dumps(plan))
    with pytest.raises(ToolError, match="Project changed"):
        call(editor, "extract_recipe", **target)
    step.pop("surface")
    step["track_matte"] = dict(asset_path="matte.png", mode="alpha")
    project.write_text(json.dumps(plan))
    masked, _ = call(editor, "effects_at", **args, frame=30)
    assert not masked["transitions"][0]["extractable"]
    with pytest.raises(ToolError, match="self-contained"):
        call(editor, "extract_recipe", **dict(target, frame=30, revision=masked["revision"]))


def test_catalog_collapses_exact_treatments_without_losing_ids(editor, monkeypatch):
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    stack = dict(effects=[dict(kind="camera_shake", amplitude=0.023)])
    args = dict(name="Blue", fps=30, frames=10)
    first, _ = call(editor, "save_recipe", **args, recipe=dict(post=stack))
    old, _ = call(editor, "save_recipe", **args, stack=stack)
    assert first["id"] == old["id"]
    reused, _ = call(editor, "save_recipe", **dict(args, name="Amber"), stack=stack)
    assert reused["id"] == first["id"] and reused["duplicate_check"]["status"] == "reused"
    second, _ = call(editor, "save_recipe", **dict(args, name="Amber"), stack=stack, keep_variant=True)
    assert second["id"] != first["id"]
    call(editor, "save_recipe", **dict(args, fps=60), stack=stack)
    call(editor, "save_recipe", **dict(args, frames=8), stack=stack)
    data, _ = call(editor, "catalog", category="custom", images=False)
    assert data["total"] == 3
    assert len(call(editor, "recipes")[0]["recipes"]) == 4
    for item in [first, second]:
        exact, _ = call(editor, "catalog", intent=item["id"], images=False)
        assert exact["items"][0]["id"] == item["id"]
        assert exact["items"][0]["kind"] == "recipe"
        assert call(editor, "recipe", recipe_id=item["id"], frames=10, as_stack=True)[0]["stack"]
    with pytest.raises(ToolError):
        call(editor, "save_recipe", **args, recipe=dict(after_clip=0, post=stack))
    with pytest.raises(ToolError):
        call(editor, "save_recipe", **args, recipe=dict(post=stack), stack=stack)


def test_author_two_input_visual_recipe(editor):
    response = asyncio.run(editor.call_tool("project_context", {"guide_for":"compose_layers", "action":"save_recipe"}))
    example = json.loads(response[0].text)["example"]
    entry, _ = call(editor, "save_recipe", **example)
    result, _ = call(editor, "recipe", recipe_id=entry["id"], frames=10, after_clip=2)
    assert result["transition"]["wipe"]["kind"] == "linear_wipe"
    assert result["transition"]["post"]["effects"][0]["kind"] == "bloom"
    with pytest.raises(ToolError, match="post-only"):
        call(editor, "recipe", recipe_id=entry["id"], frames=10, as_stack=True)

def test_surface_recipe_with_procedural_mask(editor, tmp_path):
    video(tmp_path)
    recipe = dict(
        mode="over", surface=dict(kind="cube_rotation"), wipe=dict(kind="iris_wipe"),
        track_matte=dict(noise=dict(seed=4), mode="luma"), light_wrap=dict(radius=0.04),
        blend_mode="screen", blend_strength=0.4,
    )
    saved, _ = call(editor, "save_recipe", name="Layered cube", recipe=recipe, fps=30, frames=12)
    preview, images = call(
        editor, "audition", video="cut.mp4", start_frame=14, duration_frames=12,
        candidates=[saved["id"]], cut_frame=20,
    )
    assert images and preview["items"][0]["preview_handles"] == "hold"
    expanded, _ = call(editor, "recipe", recipe_id=saved["id"], frames=12, after_clip=0)
    step = dict(expanded["transition"], left_tail=6, right_head=6)
    clips = [
        dict(asset_path="cut.mp4", source_start=1, source_end=2, timeline_start=i, timeline_end=i + 1)
        for i in range(2)
    ]
    plan = dict(fps=30, edit=dict(music_path="silence.wav", music_end=2, clips=clips,
                                  transition_fps=30, transitions=[step]))
    (tmp_path / "layers.json").write_text(json.dumps(plan))
    info, _ = call(editor, "effects_at", plan="layers.json", frame=30)
    row, = info["transitions"]
    assert row["composite"] == "cube_rotation" and row["wipe"] == "iris_wipe"
    assert row["light_wrap"] and row["matte_mode"] == "luma" and row["blend_mode"] == "screen"
    copy, _ = call(editor, "extract_recipe", plan="layers.json", frame=30, revision=info["revision"],
                   name="Layered cube", after_clip=0)
    assert copy["id"] == saved["id"]


def test_python_packages_are_data_and_share_ranking(editor, tmp_path, monkeypatch):
    from clipflow.sdk import CustomVFXLibrary

    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "library"))
    monkeypatch.setattr(ranking, "semantic", lambda cards, query: [])
    video(tmp_path)
    script = tmp_path / "never_import.py"
    script.write_text("raise RuntimeError('Unexpected import')\ndef render(frame, ctx, params): return frame\n")
    library = CustomVFXLibrary(tmp_path)
    args = dict(source=script, preview="cut.mp4", name="Orbit", description="Jade streaks", tags=["quasar"])
    saved = library.save("jade", **args)
    key = "python:" + saved["revision"]
    library.publish("jade", revision=saved["revision"])
    found, images = call(editor, "catalog", intent="quasar")
    item = found["items"][0]
    assert item["id"] == key and item["scope"] == "project"
    assert item["engine"] == item["route"] == "python" and item["placements"] == ["shot", "transition"]
    assert item["preview"] == "stored_demo" and images[0].startswith(b"\xff\xd8")
    assert call(editor, "catalog", category="python", placement="transition")[0]["total"] == 1
    assert item["sdk_transition_roles"] == ["outgoing", "incoming", "post"]
    assert call(editor, "catalog", images=False)[0]["total"] == 141
    other = tmp_path / "other"
    other.mkdir()
    second = create_compact_server(SimpleNamespace(workspace=Workspace(other)))
    personal, _ = call(second, "catalog", intent="Jade streaks", images=False)
    assert personal["items"][0]["scope"] == "personal"
    changed = CustomVFXLibrary(other)
    (other / script.name).write_bytes(script.read_bytes())
    video(other)
    changed.save("jade", keep_variant=True, **dict(args, name="New orbit", source=script.name))
    assert call(second, "catalog", category="python")[0]["total"] == 2
    with pytest.raises(ToolError, match="prepare_python_trial"):
        call(editor, "audition", video="cut.mp4", start_frame=2, duration_frames=6, candidates=[key])
    folder = Path(saved["path"])
    (folder / "preview.mp4").write_bytes(b"changed")
    damaged, _ = call(editor, "catalog", intent=key)
    assert damaged["invalid_custom"] == 1 and damaged["items"][0]["preview"] == "unavailable"
    (folder / "manifest.json").write_text("{}")
    fallback, _ = call(editor, "catalog", intent=key)
    assert fallback["invalid_custom"] == 1 and fallback["items"][0]["scope"] == "personal"


def test_python_trial_pins_source_and_window(editor, tmp_path, monkeypatch):
    import runpy

    from clipflow.application.editing.vfx_preview import read_preview_frames, rgb
    from clipflow.application.mcp.python_vfx import _signature
    from clipflow.contracts.custom_vfx import VFXParams
    from clipflow.sdk import CustomVFXLibrary, EditSources, prepare_python_trial

    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "library"))
    video(tmp_path)
    script = tmp_path / "invert.py"
    script.write_text(
        "def render(frame, ctx, params):\n"
        "    out = frame.copy()\n"
        "    out[..., :3] = frame[..., 3:] - frame[..., :3]\n"
        "    return out\n"
    )
    render = runpy.run_path(str(script))["render"]
    saved = CustomVFXLibrary(tmp_path).save(
        "invert", source=script, preview="cut.mp4", name="Negate", description="Reverse all colors"
    )
    key = "python:" + saved["revision"]
    window = dict(video="cut.mp4", start_frame=2, duration_frames=8)

    class Params(VFXParams):
        compression: float = 1.0
        groups: list[dict[str, int]] = [{"seed": 3}]

    trial = prepare_python_trial(tmp_path, key, render, Params(), **window)
    transported = dict(trial, params={"compression": 1, "groups": [{"seed": 3.0}]})
    replay, _ = call(editor, "audition", **window, candidates=[transported])
    for changed in (True, "1", 1.0000000000000002, 0.999):
        stale = dict(transported, params=dict(transported["params"], compression=changed))
        with pytest.raises(ToolError, match="different preview"):
            call(editor, "audition", **window, candidates=[stale])
    result, images = call(editor, "audition", **window, candidates=[trial, "invert"], movie=True)
    first, second = result["items"]
    assert first["id"] == key and first["max_rgb_delta"] > 100
    assert replay["items"][0]["max_rgb_delta"] == first["max_rgb_delta"]
    assert first["max_rgb_delta"] == second["max_rgb_delta"]
    assert images and (tmp_path / result["comparison"]).is_file()
    with pytest.raises(ToolError, match="different preview"):
        call(editor, "audition", **dict(window, start_frame=3), candidates=[trial])
    with pytest.raises(ToolError, match="different preview"):
        call(editor, "audition", **window, candidates=[dict(trial, params={"strength": 1})])
    with pytest.raises(ToolError, match="prepared Python trial"):
        call(editor, "audition", **window, candidates=[dict(trial, trial="../bad")])
    path = tmp_path / "output/mcp" / ("python-vfx-" + trial["trial"]) / "trial.rgb"
    frames, rate = read_preview_frames(tmp_path / "cut.mp4", 2, 8)
    legacy = _signature(key, 2, frames, rate, trial["params"])
    legacy.update(path.read_bytes())
    assert legacy.hexdigest() != trial["checksum"]
    call(editor, "audition", **window, candidates=[dict(trial, checksum=legacy.hexdigest())])
    export = EditSources(tmp_path, script, fps=30)
    effect = export.python_effect(key, render, Params(**trial["params"]))
    rendered = [
        rgb(effect.apply(frame, i + 2, name="Negate", start_frame=2, frame_count=8))
        for i, frame in enumerate(frames)
    ]
    assert np.stack(rendered).tobytes() == path.read_bytes()
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ToolError, match="different preview"):
        call(editor, "audition", **window, candidates=[trial])
    script.write_text("def render(frame, ctx, params): return frame")
    with pytest.raises(ValueError, match="source revision"):
        prepare_python_trial(tmp_path, key, render, VFXParams(), **window)


def test_trial_numbers_preserve_large_seeds_and_boolean_types():
    from clipflow.application.mcp.python_vfx import _trial_numbers
    from clipflow.infrastructure.json_io import digest_json

    def signature(value):
        return digest_json(_trial_numbers({"p": [value]}))

    assert signature(0) == signature(-0.0)
    assert signature(1) == signature(1.0)
    assert signature(True) != signature(1)
    assert signature(2**53) != signature(2**53 + 1)
    assert signature(2**53 + 1) != signature(float(2**53 + 1))


def test_recipe_aliases_and_save_checks(editor, tmp_path, monkeypatch):
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    video(tmp_path)
    old, new = "transition:whip_pan", "recipe:whip_pan"
    result, _ = call(editor, "catalog", intent=old, used=[old], images=False)
    assert result["items"][0]["id"] == new and result["items"][0]["used"]
    assert all(not row["id"].startswith("transition:") for row in result["items"])
    def get(key):
        return call(editor, "recipe", recipe_id=key, frames=12, after_clip=0)[0]
    assert get(old) == get(new)
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12, cut_frame=20)
    assert call(editor, "audition", **args, candidates=[old]) == call(editor, "audition", **args, candidates=[new])
    saved, _ = call(editor, "save_recipe", name="Custom pan", fps=30, transition=get(old)["transition"])
    report = saved["duplicate_check"]
    assert report["compared"] >= 138 and report["status"] == "review"
    assert len(report["candidates"]) == 5
    assert report["candidates"][0]["id"] == new
    assert report["candidates"][0]["pixel_match"]
    assert (tmp_path / saved["path"]).is_file()


def test_unsaved_recipes_match_saved_frames(editor, tmp_path, monkeypatch):
    from clipflow.application.mcp import vfx

    video(tmp_path)
    captured = []

    def capture(ws, rows, rate):
        captured.append(np.asarray(rows))
        return "comparison.mp4"

    monkeypatch.setattr(vfx, "_movie", capture)
    raw = call(editor, "recipe", recipe_id="recipe:whip_pan", frames=12, after_clip=0)[0]["transition"]
    raw.pop("after_clip")
    raw["surface"]["reverse"] = True
    inline = dict(recipe={k:v for k,v in raw.items() if k!="duration_frames"}, frames=12)
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12, cut_frame=18, movie=True)
    result, images = call(editor, "audition", **args, candidates=[raw, inline, "recipe:whip_pan"])
    assert images and result["items"][0]["frames"] == 9
    assert "settings" not in result["items"][0]
    assert result["items"][0]["duplicate_check"]["compared"] >= 138
    assert result["items"][1]["preview_max_error"] == {"draft-1": 0}
    assert not (tmp_path / ".clipflow-recipes").exists()
    assert np.array_equal(captured[0][1], captured[0][2])
    assert not np.array_equal(captured[0][1], captured[0][3])
    saved = call(editor, "save_recipe", name="Reverse", fps=30, transition=raw)[0]
    replay, _ = call(editor, "audition", **args, candidates=[saved["id"], {"transition":raw}], include_draft_settings=True)
    assert replay["items"][1]["settings"] == {"transition":raw}
    assert replay["items"][1]["duplicate_check"]["best"]["id"] == saved["id"]
    for row in captured[1][1:]:
        assert np.array_equal(row, captured[0][1])


def test_unsaved_recipe_shot_and_invalid_inputs(editor, tmp_path):
    video(tmp_path)
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12)
    stack = {"effects":[{"kind":"bloom"}]}
    shot = {"duration_frames":12, "post":stack}
    data, _ = call(editor, "audition", **args, candidates=[shot, stack])
    assert data["items"][0]["route"] == "stack"
    assert data["items"][0]["max_rgb_delta"] == data["items"][1]["max_rgb_delta"]
    join = dict(duration_frames=12, mode="over", wipe={"kind":"linear_wipe"})
    with pytest.raises(ToolError, match="cut_frame"):
        call(editor, "audition", **args, candidates=[join])
    for bad in [dict(join, unknown=True), dict(recipe=join, frames=5), dict(transition=join, extra=True),
                dict(duration_frames=12), dict(join, track_matte=dict(mode="alpha", asset_path="x.png"))]:
        with pytest.raises(ToolError):
            call(editor, "audition", **args, candidates=[bad], cut_frame=20)
    assert not (tmp_path / ".clipflow-recipes").exists()


def test_draft_duplicate_check_before_save(editor, tmp_path):
    import copy

    video(tmp_path)
    raw = call(editor, "recipe", recipe_id="recipe:whip_pan", frames=12, after_clip=0)[0]["transition"]
    tiny = copy.deepcopy(raw)
    for key in tiny["post"]["effects"][0]["length"]["keys"][3:5]:
        key["value"] = 0.321
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12, cut_frame=20, images=False)
    result, images = call(editor, "audition", **args, candidates=[raw, tiny, "recipe:whip_pan"])
    stock, variant, builtin = result["items"]
    check = stock["duplicate_check"]
    assert check["status"] == "review" and check["best"]["id"] == builtin["id"]
    assert check["best"]["pixel_match"] and check["best"]["max_error"] == 0
    assert not variant["duplicate_check"]["best"]["pixel_match"]
    assert "draft-1" in variant["preview_max_error"]
    assert not images and not (tmp_path / ".clipflow-recipes").exists()
    assert "duplicate_check" not in builtin and "settings" in builtin


def test_semantic_cache_reuses_unchanged_labels(monkeypatch):
    import clipflow.catalog.encoder as encoder

    calls = []

    class Encoder:
        identity = {"model": "test-mixed"}

        def encode(self, docs):
            calls.append(docs)
            return np.ones((len(docs), 2))

    monkeypatch.setattr(encoder, "LocalTextEncoder", Encoder)
    monkeypatch.setattr(ranking, "_EMBEDDINGS", ranking.OrderedDict())
    first, second = [ranking.Card(k, "image", "asset", k) for k in ("moon", "star")]
    ranking.semantic([first], "sky")
    ranking.semantic([first, second], "light")
    assert calls == [["sky"], [first.terms], ["light"], [second.terms]]


def test_layer_trial_promotion_and_pagination(editor, tmp_path, monkeypatch):
    from PIL import Image

    (tmp_path / "overlays").mkdir()
    Image.new("RGBA", (160, 90), (0, 255, 0, 90)).save(tmp_path / "overlays/wash.png")
    monkeypatch.setattr(ranking, "lexical", lambda *_: [])

    def order(cards, query):
        layer = [i for i, c in enumerate(cards) if c.route == "overlay"]
        rest = [i for i, c in enumerate(cards) if c.route == "stack"]
        index = 7 if query == "near" else 13
        return rest[:index] + layer + rest[index : index + 6]

    monkeypatch.setattr(ranking, "semantic", order)
    first, _ = call(editor, "catalog", intent="near", images=False)
    assert first["items"][3]["path"] == "overlays/wash.png"
    assert first["layer_trials"][0]["candidates"] == [first["items"][0]["id"], "blend:normal"]
    assert first["layer_trials"][0]["combine"] is True
    for limit in (3, 6, 8):
        ids = []
        page = 1
        while page:
            data, _ = call(editor, "catalog", intent="near", images=False, limit=limit, page=page)
            ids.extend(item["id"] for item in data["items"])
            page = data["next_page"]
        assert len(ids) == len(set(ids)) == first["total"]
        assert ids[3] == "local:overlays/wash.png"
    for opts in [
        dict(intent="far"),
        dict(intent="near", types=["vfx"]),
        dict(intent="near", used=["local:overlays/wash.png"]),
    ]:
        data, _ = call(editor, "catalog", images=False, **opts)
        assert "layer_trials" not in data


def test_combined_trial_blends_after_effect(editor, tmp_path, monkeypatch):
    from PIL import Image

    from clipflow.application.mcp import vfx

    video(tmp_path)
    Image.new("RGBA", (160, 90), (0, 255, 0, 128)).save(tmp_path / "wash.png")
    seen = []

    def movie(ws, rows, rate):
        seen.extend(rows)
        return "captured"

    monkeypatch.setattr(vfx, "_movie", movie)
    opts = dict(
        video="cut.mp4",
        start_frame=5,
        duration_frames=9,
        candidates=["zoom_blur", "blend:normal"],
        overlay=dict(path="wash.png", opacity=1.0),
    )
    out, images = call(editor, "audition", combine=True, movie=True, **opts)
    assert len(images) == 1 and len(seen) == 4
    assert out["items"][-1]["components"] == [1, 2]
    assert out["items"][1]["settings"]["start_frame"] == 5
    raw, fx, layer, both = [np.asarray(row, dtype="f") for row in seen]
    assert not np.array_equal(raw, fx)
    np.testing.assert_allclose(layer, raw * (127 / 255) + [0, 128, 0], atol=1)
    np.testing.assert_allclose(both, fx * (127 / 255) + [0, 128, 0], atol=1)
    assert not np.array_equal(layer, both)
    plain, _ = call(editor, "audition", **opts)
    assert plain["items"] == out["items"][:2]
    for change in [
        dict(candidates=["zoom_blur"]),
        dict(overlay=None),
        dict(candidates=["blend:normal", "blend:screen"]),
        dict(candidates=["zoom_blur", "echo"]),
    ]:
        with pytest.raises(ToolError, match="combine"):
            call(editor, "audition", combine=True, **{**opts, **change})


def test_repeat_intent_reuses_only_a_matching_fresh_trial(editor, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from PIL import Image

    from clipflow import sdk
    from clipflow.application.mcp import visual_context

    video(tmp_path)
    layer = tmp_path / "overlays/zoom_blur.png"
    layer.parent.mkdir()
    Image.new("RGB", (160, 90), "red").save(layer)
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    monkeypatch.setenv("CLIPFLOW_SEARCH_SESSION", "shared")
    search = Mock(wraps=sdk.visual_catalog)
    monkeypatch.setattr(sdk, "visual_catalog", search)
    args = dict(video="cut.mp4", start_frame=3, duration_frames=6, candidates=["zoom_blur"])
    page, _ = call(editor, "catalog", query="zoom_blur", images=False)
    expected = sdk.audition(tmp_path, **args, catalog_page=page)
    assert expected["automatic_layer"]["status"] == "compared"
    assert sdk.audition(tmp_path, **args, intent="zoom_blur") == expected
    search.assert_not_called()
    call(editor, "catalog", intent="zoom_blur", limit=5, images=False)
    assert sdk.audition(tmp_path, **args, intent="zoom_blur") == expected
    assert sdk.audition(tmp_path, **args, intent="zoom_blur") == expected
    assert search.call_count == 1
    with monkeypatch.context() as patch:
        now = visual_context.time()
        patch.setattr(visual_context, "time", lambda: now + visual_context.SESSION_TTL + 1)
        sdk.audition(tmp_path, **args, intent="zoom_blur")
        assert search.call_count == 2
        Image.new("RGB", (160, 90), "green").save(layer)
        assert sdk.audition(tmp_path, **args, intent="zoom_blur")["sheets"] != expected["sheets"]
        assert search.call_count == 3
        sdk.audition(tmp_path, **args, intent="radial streaks")
        assert search.call_count == 4


def test_cross_process_catalog_handoff(editor, tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    from PIL import Image

    from clipflow import sdk
    from clipflow.application.mcp import visual_context

    video(tmp_path)
    folder = tmp_path / "data/overlays"
    folder.mkdir(parents=True)
    layer = folder / "zoom_blur.png"
    Image.new("RGBA", (160, 90), (200, 60, 50, 127)).save(layer)
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    monkeypatch.setenv("CLIPFLOW_SEARCH_SESSION", "first")
    args = dict(video="cut.mp4", start_frame=3, duration_frames=6, candidates=["zoom_blur"])
    page, _ = call(editor, "catalog", intent="zoom_blur", images=False)
    data, sheets = call(editor, "audition", **args)
    assert data["automatic_layer"]["status"] == "compared"
    script = (
        "import json,sys; from clipflow.sdk import audition; "
        "r=audition(sys.argv[1],**json.loads(sys.argv[2])); "
        "sys.stdout.buffer.write(r['sheets'][0])"
    )
    received = subprocess.check_output(
        [sys.executable, "-c", script, str(tmp_path), json.dumps(args)],
        env=dict(os.environ, PYTHONPATH=str(Path(sdk.__file__).resolve().parents[1])),
    )
    assert received == sheets[0]
    plain = sdk.audition(tmp_path, **args, combine=False)
    assert sdk.audition(tmp_path, **args, catalog_page={}) == plain
    assert sdk.audition(tmp_path, **args, images=False)["items"] == plain["items"]
    assert sdk.audition(tmp_path, **args, intent="") == plain
    monkeypatch.setenv("CLIPFLOW_SEARCH_SESSION", "second")
    assert sdk.audition(tmp_path, **args) == plain
    assert sdk.audition(tmp_path, **args, catalog_page=page)["items"] == data["items"]
    monkeypatch.setenv("CLIPFLOW_SEARCH_SESSION", "first")
    other = tmp_path / "other"
    other.mkdir()
    (other / "cut.mp4").write_bytes((tmp_path / "cut.mp4").read_bytes())
    assert sdk.audition(other, **args) == plain
    now = visual_context.time()
    with monkeypatch.context() as patch:
        patch.setattr(visual_context, "time", lambda: now + visual_context.SESSION_TTL + 1)
        assert sdk.audition(tmp_path, **args) == plain
    assert sdk.audition(tmp_path, **args)["items"] == data["items"]
    layer.write_bytes(b"changed")
    assert sdk.audition(tmp_path, **args) == plain
    Image.new("RGBA", (160, 90), (40, 30, 60, 127)).save(layer)
    sdk.visual_catalog(tmp_path, "zoom_blur")
    assert call(editor, "audition", **args)[0]["automatic_layer"]["status"] == "compared"
    call(editor, "catalog", intent="zoom_blur", types=["vfx"], images=False)
    assert sdk.audition(tmp_path, **args) == plain
    cache = next((tmp_path / "cache").rglob("visual-trials/*.json"))
    cache.write_text("{")
    assert sdk.audition(tmp_path, **args) == plain


def test_hook_session_matches_sdk_thread_and_skips_ambiguous_turns(editor, tmp_path, monkeypatch):
    from PIL import Image

    from clipflow import sdk

    video(tmp_path)
    (tmp_path / "overlays").mkdir()
    Image.new("RGB", (160, 90), "red").save(tmp_path / "overlays/zoom_blur.png")
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    for session in ["first", "second"]:
        options = dict(op="event", event="UserPromptSubmit", session_id=session, turn_id="turn")
        asyncio.run(editor.call_tool("review_edit", dict(action="workflow", options=options)))
        call(editor, "catalog", intent="zoom_blur", images=False)
    monkeypatch.setenv("CODEX_THREAD_ID", "first")
    assert sdk.audition(tmp_path, "cut.mp4", 0, 5, ["zoom_blur"])["automatic_layer"]["status"] == "compared"
    monkeypatch.setenv("CODEX_THREAD_ID", "second")
    assert "automatic_layer" not in sdk.audition(tmp_path, "cut.mp4", 0, 5, ["zoom_blur"])


def test_sdk_and_mcp_share_audition_without_placement(editor, tmp_path, monkeypatch):
    from PIL import Image

    from clipflow import sdk

    video(tmp_path)
    shared = tmp_path / "data/overlays"
    shared.mkdir(parents=True)
    Image.new("RGBA", (160, 90), (22, 233, 180, 120)).save(shared / "zoom_blur.png")
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    script = sdk.EditSources.script_directory(tmp_path, "demo") / "edit.py"
    script.write_text("pass\n")
    recorder = sdk.EditSources(tmp_path, script, fps=24)
    page, _ = call(editor, "catalog", intent="zoom_blur", images=False)
    opts = dict(video="cut.mp4", start_frame=2, duration_frames=5, candidates=["zoom_blur", "echo"])
    expected, sheets = call(editor, "audition", **opts)
    assert expected["automatic_layer"]["status"] == "compared"
    assert sdk.visual_catalog(tmp_path, "zoom_blur") == dict(page, sheets=[])
    assert recorder.audition(**opts, intent="zoom_blur") == dict(expected, sheets=sheets)
    monkeypatch.setattr(sdk, "visual_catalog", lambda *_: pytest.fail("Unexpected search"))
    assert sdk.audition(tmp_path, **opts, catalog_page=page) == dict(expected, sheets=sheets)
    plain = recorder.audition(**opts, combine=False, intent="zoom_blur")
    assert plain["items"] == expected["items"][:2]
    assert recorder.audition(**opts) == plain
    assert recorder.cues == {}
    assert not (tmp_path / ".clipflow-library/visual-media").exists()
    with pytest.raises(ValueError, match="intent or catalog_page"):
        recorder.audition(**opts, intent="zoom_blur", catalog_page=page)


def test_sdk_stack_movie_and_bounds(tmp_path):
    from clipflow.contracts.effect_stack import EffectStack
    from clipflow.sdk import audition

    video(tmp_path)
    stack = EffectStack(effects=[{"kind": "zoom_blur", "amount": 0.06}])
    args = (tmp_path, "cut.mp4", 1)
    trial = audition(*args, 6, [stack], images=False, movie=True)
    assert not trial["sheets"] and (tmp_path / trial["comparison"]).is_file()
    assert trial["items"][0]["route"] == "stack"
    for length in (2, 61, 6.5):
        with pytest.raises(ValueError, match="3 to 60"):
            audition(*args, length, [stack])
    with pytest.raises(ValueError, match="one to three"):
        audition(*args, 6, ["zoom_blur"] * 4)


def test_automatic_layer_matches_latest_catalog_only(editor, tmp_path, monkeypatch):
    from PIL import Image

    video(tmp_path)
    shared = tmp_path / "data/overlays"
    shared.mkdir(parents=True)
    upper = shared / "zoom_blur.png"
    Image.new("RGBA", (160, 90), (0, 255, 0, 160)).save(upper)
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    args = dict(video="cut.mp4", start_frame=2, duration_frames=5, candidates=["zoom_blur"])
    original, _ = call(editor, "audition", **args)
    found, _ = call(editor, "catalog", intent="zoom_blur", images=False)
    assert found["layer_trials"][0]["candidates"][0] == "zoom_blur"
    data, pictures = call(editor, "audition", **args)
    assert data["automatic_layer"] == dict(status="compared", path="shared:overlays/zoom_blur.png")
    assert len(pictures) == 1 and len(data["items"]) == 3
    assert data["items"][0] == original["items"][0]
    assert data["items"][1]["settings"]["path"] == data["automatic_layer"]["path"]
    assert not (tmp_path / ".clipflow-library/visual-media").exists()
    assert call(editor, "audition", combine=False, **args)[0] == original
    assert call(editor, "audition", images=False, **args)[0] == original
    assert len(call(editor, "audition", **dict(args, candidates=["echo"]))[0]["items"]) == 1
    for keys, selected in [(["zoom_blur", "echo"], 1), (["echo", "zoom_blur", "animation:camera_hit"], 2)]:
        opts = dict(args, candidates=keys)
        plain, _ = call(editor, "audition", combine=False, **opts)
        multi, _ = call(editor, "audition", **opts)
        assert multi["items"][:-2] == plain["items"]
        assert multi["items"][-1]["components"] == [selected, len(keys) + 1]
        assert multi["items"][-1]["id"] == data["items"][-1]["id"]
        assert multi["items"][-1]["max_rgb_delta"] == data["items"][-1]["max_rgb_delta"]
        assert multi["automatic_layer"] == data["automatic_layer"]
    another = create_compact_server(SimpleNamespace(workspace=Workspace(tmp_path)))
    assert call(another, "audition", **args)[0] == original
    upper.unlink()
    fallback, _ = call(editor, "audition", **args)
    assert fallback["automatic_layer"]["status"] == "unavailable"
    assert fallback["items"] == original["items"]
    call(editor, "catalog", intent="zoom_blur", types=["vfx"], images=False)
    assert call(editor, "audition", **args)[0] == original


@pytest.mark.parametrize("recipe", ["animation:camera_hit", "recipe:impact", "builtin:ghosting"])
def test_layer_trial_uses_shot_recipe_after_unlisted_effect(editor, tmp_path, monkeypatch, recipe):
    from PIL import Image

    from clipflow import sdk

    video(tmp_path)
    (tmp_path / "overlays").mkdir()
    Image.new("RGBA", (160, 90), (220, 15, 70, 128)).save(tmp_path / "overlays/ink.png")

    def order(cards, query):
        keys = [c.key for c in cards]
        chosen = ["recipe:linear_wipe", "local:overlays/ink.png"]
        if query == "recoil":
            chosen.append(recipe)
        return [keys.index(key) for key in chosen]

    monkeypatch.setattr(ranking, "semantic", order)
    monkeypatch.setattr(ranking, "lexical", lambda *_: [])
    page, _ = call(editor, "catalog", intent="recoil", images=False)
    assert page["layer_trials"][0]["candidates"] == [recipe, "blend:normal"]
    opts = dict(video="cut.mp4", start_frame=1, duration_frames=8, candidates=["zoom_blur", recipe])
    auto, sheets = call(editor, "audition", **opts)
    assert auto["automatic_layer"]["status"] == "compared"
    assert auto["items"][-1]["components"] == [2, 3]
    assert auto["items"][-1]["id"] == recipe + " + blend:normal"
    assert sdk.audition(tmp_path, **opts, catalog_page=page) == dict(auto, sheets=sheets)
    plain, _ = call(editor, "audition", combine=False, **opts)
    assert auto["items"][:2] == plain["items"]
    cuts, _ = call(editor, "catalog", intent="wipe", images=False)
    assert "layer_trials" not in cuts
    assert call(editor, "audition", **opts)[0] == plain


def test_auto_layer_follows_alternate_stack_and_preserves_manual_options(editor, tmp_path, monkeypatch):
    from PIL import Image

    video(tmp_path)
    (tmp_path / "overlays").mkdir()
    Image.new("RGB", (160, 90), "orange").save(tmp_path / "overlays/sparks.jpg")

    def order(cards, query):
        ids = [c.key for c in cards]
        return [ids.index(key) for key in ("local:overlays/sparks.jpg", "transform", "zoom_blur")]

    monkeypatch.setattr(ranking, "semantic", order)
    monkeypatch.setattr(ranking, "lexical", lambda *_: [])
    page, _ = call(editor, "catalog", intent="fast rush", images=False)
    assert page["layer_trials"][0]["candidates"][0] == "transform"
    args = dict(video="cut.mp4", start_frame=10, duration_frames=6)
    result, _ = call(editor, "audition", candidates=["zoom_blur"], **args)
    assert result["automatic_layer"]["status"] == "compared"
    assert [i["id"] for i in result["items"]] == ["zoom_blur", "blend:normal", "zoom_blur + blend:normal"]
    assert not (tmp_path / ".clipflow-library/visual-media").exists()
    pair = dict(
        candidates=["zoom_blur", "blend:screen"],
        overlay={**page["layer_trials"][0]["overlay"], "opacity": 0.27},
        **args,
    )
    separate, _ = call(editor, "audition", combine=False, **pair)
    combined, _ = call(editor, "audition", **pair)
    assert combined["automatic_layer"]["status"] == "compared"
    assert combined["items"][:2] == separate["items"]
    assert combined["items"][2]["id"] == "zoom_blur + blend:screen"
    explicit, _ = call(editor, "audition", combine=True, **pair)
    assert combined["items"] == explicit["items"]
    manual, _ = call(
        editor,
        "audition",
        candidates=["zoom_blur", "blend:screen"],
        combine=True,
        overlay={"path": "cut.mp4"},
        **args,
    )
    assert "automatic_layer" not in manual
    assert manual["items"][1]["settings"]["path"] == "cut.mp4"
    for option in [
        dict(candidates=["zoom_blur"], cut_frame=13),
        dict(candidates=[{"effects": [{"kind": "zoom_blur"}]}]),
    ]:
        assert "automatic_layer" not in call(editor, "audition", **args, **option)[0]
