"""Exercise registry discovery, sheet generation and real-video comparison through compact MCP."""

import asyncio
import base64
import json
from pathlib import Path

import numpy as np
import pytest

from clipflow.core.workspace import Workspace
from clipflow.picture.effects.custom_recipes import load_custom, save_custom
from clipflow.picture.effects.search import effect_search as ranking
from clipflow.picture.trials.visual_catalog import catalog
from clipflow.sdk import audition, effect, effect_index
from tests.helpers.compact import client

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


@pytest.fixture(autouse=True)
def isolated_visual_library(tmp_path, monkeypatch):
    """Keep exact catalog counts independent of the user's saved media and effects."""

    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "library"))
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture(autouse=True)
def fresh_model_load(monkeypatch):
    """Keep a model that an earlier test is still loading from changing how this test ranks."""
    monkeypatch.setattr(ranking, "_warming", None)


def call(editor, action, **options):
    reply = asyncio.run(editor.call_tool("edit_visuals", dict(action=action, options=options)))
    return json.loads(reply[0].text), [base64.b64decode(p.data) for p in reply if p.type == "image"]


def preview_shots(root, **options):
    result = audition(root, **options)
    return result, result.pop("sheets")


def test_discovery(editor, monkeypatch):
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    result, images = call(editor, "catalog", intent="flash", limit=2)
    assert result["items"][0]["id"] == "flash" and images[0].startswith(b"\xff\xd8")
    alias, _ = call(editor, "catalog", query="flash", limit=2, images=False)
    assert alias["items"] == result["items"]
    blur = call(editor, "catalog", intent="directional_blur", images=False)[0]
    # A script needs the call itself. Without it agents read the package to find the function.
    assert blur["items"][0]["python"].startswith('clipflow.sdk.effect(image, "directional_blur", frame=n, frame_count=total, length')
    assert "BGR uint8" in blur["next"] and "python" in result["items"][0]
    with pytest.raises(ToolError, match="one of intent or query"):
        call(editor, "catalog", intent="flash", query="blur")
    result, images = call(editor, "catalog", category="stack", images=False, page=2, limit=4)
    assert result["total"] == 10 and result["next_page"] == 3 and not images
    with pytest.raises(ToolError):
        call(editor, "catalog", limit=9)
    with pytest.raises(ToolError):
        call(editor, "catalog", category="missing")


@pytest.mark.parametrize("placement, total", [(None, 10), ("overlay", 9)])
def test_all_cards_render(tmp_path, placement, total):
    ids = []
    for page in range(1, 3):
        data = catalog(Workspace(tmp_path), page=page, limit=8, placement=placement)
        assert data["sheets"][0].startswith(b"\xff\xd8")
        ids.extend(row["id"] for row in data["items"])
    assert len(ids) == len(set(ids)) == total
    assert all(key.startswith("blend:") == (placement == "overlay") for key in ids)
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


def _recorder(tmp_path, name, fps):
    from clipflow.sdk import EditSources

    script = tmp_path / "output" / name / "scripts" / "edit.py"
    script.parent.mkdir(parents=True)
    script.write_text("pass\n")
    return EditSources(tmp_path, script, fps=fps)


def test_adaptive_trial_replays_in_sdk(tmp_path):
    from PIL import Image

    from clipflow import sdk

    video(tmp_path)
    Image.new("RGBA", (160, 90), (0, 255, 0, 255)).save(tmp_path / "upper.png")
    args = dict(video="cut.mp4", start_frame=0, duration_frames=5, candidates=["blend:normal"],
                overlay=dict(path="upper.png", opacity=1), adapt=dict(position=[.5, .75], scale=.4))
    result, sheets = preview_shots(tmp_path, **args)
    assert sheets[0].startswith(b"\xff\xd8")
    fit = result["adaptation"]
    assert fit["status"] == "placement_only" and fit["fitted_item"] == 2
    recorder = _recorder(tmp_path, "demo", fps=30)
    with recorder.overlay(**fit["sdk"]) as apply:
        frame = apply(np.zeros((90, 160, 3), np.uint8), 0)
        assert not frame[:40].any()
        assert frame[65, 80, 1] == 255
    fade = dict(keys=[dict(at=0, value=0), dict(at=1, value=1)])
    with recorder.overlay("upper.png", 5, 4, opacity=fade) as apply:
        assert not apply(np.zeros((90, 160, 3), np.uint8), 5).any()
        frame = apply(np.zeros((90, 160, 3), np.uint8), 6)
        assert frame[45, 80, 1] == pytest.approx(64, abs=1)
    with pytest.raises(ValueError, match="normalized"):
        sdk.audition(tmp_path, **dict(args, adapt={"position": [1.5, 0]}))


def test_adapt_once_and_fallback(tmp_path, monkeypatch):
    from PIL import Image

    from clipflow.picture.trials import adaptive as adaptive_trial
    from clipflow.picture.trials import visual_audition as vfx

    video(tmp_path)
    for name, color in [("upper", "red"), ("changed", "blue")]:
        Image.new("RGBA", (160, 90), color).save(tmp_path / (name + ".png"))
    monkeypatch.setattr(vfx, "audition_controls", lambda *a: dict(editable="hyperframes"))
    args = dict(video="cut.mp4", start_frame=0, duration_frames=5,
                candidates=["zoom_blur", "blend:normal"], combine=True,
                overlay=dict(path="upper.png"), adapt=dict(parameters={"title": "New"}))
    denied = preview_shots(tmp_path, **args)[0]["adaptation"]
    assert denied["status"] == "placement_only" and "trusted" in denied["reason"]
    calls = []

    def render(ws, path, parameters, grants):
        calls.append((path, parameters))
        return dict(status="rendered", media="changed.png")

    monkeypatch.setattr(adaptive_trial, "render_variant", render)
    data, _ = preview_shots(tmp_path, **args)
    assert calls == [("upper.png", {"title": "New"})]
    assert data["adaptation"]["fitted_item"] == 5
    assert data["items"][2]["components"] == [1, 2]
    assert data["items"][3]["settings"]["path"] == data["adaptation"]["sdk"]["path"] == "changed.png"
    del args["adapt"]
    auto, _ = preview_shots(tmp_path, **args)
    assert auto["adaptation"]["fitted_item"] == 4 and len(calls) == 1


def _slide():
    return dict(duration_frames=12, mode="over", surface=dict(kind="slide"),
                post=dict(effects=[dict(kind="directional_blur")]))


def test_real_cut_and_replay(tmp_path):
    import av

    video(tmp_path)
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12)
    original = (tmp_path / "cut.mp4").read_bytes()
    stack = dict(effects=[dict(kind="zoom_blur", amount=0.23), dict(kind="chromatic_aberration")])
    data, images = preview_shots(tmp_path, **args,
        cut_frame=20,
        candidates=[_slide(), "flash", stack],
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
    assert (tmp_path / "cut.mp4").read_bytes() == original


def test_saved_and_invalid(editor, tmp_path, monkeypatch):
    from clipflow.picture.trials import visual_catalog

    video(tmp_path)
    saved = save_custom(Workspace(tmp_path), name="warm fade", fps=30, frames=8, stack={"effects": [{"kind": "flash"}]}
    )
    with monkeypatch.context() as patch:
        patch.setattr(visual_catalog, "builtins", lambda: pytest.fail("Saved cards loaded built-ins"))
        cards, invalid = visual_catalog.saved_cards(Workspace(tmp_path))
        assert [card.key for card in cards] == [saved["id"]] and invalid == 0
    result, _ = call(editor, "catalog", category="custom")
    assert result["items"][0]["id"] == saved["id"]
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12)
    result, _ = preview_shots(tmp_path, **args, candidates=[saved["id"]], cut_frame=20)
    assert result["items"][0]["frames"] == 8 and result["items"][0]["start_frame"] == 16
    for change in [
        dict(candidates=[]),
        dict(candidates=["missing"]),
        dict(candidates=[_slide()]),
        dict(start_frame=36),
        dict(video="../outside.mp4"),
        dict(cut_frame=1),
        dict(duration_frames=61),
    ]:
        with pytest.raises(ValueError):
            preview_shots(tmp_path, **{**args, "candidates": ["flash"], **change})


def test_blend_selection_and_application(editor, tmp_path):
    video(tmp_path)
    general, _ = call(editor, "catalog", intent="screen", images=False)
    assert all(item["route"] != "blend" for item in general["items"])
    direct, _ = call(editor, "catalog", intent="blend:screen", images=False)
    assert direct["items"][0]["id"] == "blend:screen"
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
    result, images = preview_shots(tmp_path, **args, overlay=overlay)
    assert images
    assert [item["id"] for item in result["items"]] == args["candidates"]
    screen = result["items"][0]
    assert screen["max_rgb_delta"] > result["items"][1]["max_rgb_delta"]
    assert screen["settings"]["source_start_seconds"] == 0.8
    assert screen["settings"]["blend_mode"] == "screen"
    assert screen["settings"]["opacity"] == 0.6
    assert screen["python"] == "EditSources.overlay" and "video" not in screen["settings"]
    with pytest.raises(ValueError, match="need overlay"):
        preview_shots(tmp_path, **args)
    with pytest.raises(ValueError):
        preview_shots(tmp_path, **args, overlay=dict(path="../other.mp4"))
    with pytest.raises(ValueError):
        preview_shots(tmp_path, **args, overlay=dict(path="cut.mp4", opacity=2))
    with pytest.raises(ValueError):
        preview_shots(tmp_path, **args, overlay=dict(path="cut.mp4", source_start_seconds=2))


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


def test_sdk_overlay_and_audition_match_at_peak(tmp_path):
    video(tmp_path)
    _pulse(tmp_path / "data/overlays/pulse.mov", 18)
    ref = "shared:overlays/pulse.mov"
    args = dict(video="cut.mp4", start_frame=5, duration_frames=9, candidates=["blend:normal"])
    data, _ = preview_shots(tmp_path, **args, overlay=dict(path=ref, peak_frame=8))
    settings = data["items"][0]["settings"]
    assert settings["source_start_seconds"] == pytest.approx(15 / 30)
    recorder = _recorder(tmp_path, "test", fps=30)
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
    with recorder.overlay(ref, 5, 9, peak_frame=8) as sample:
        np.testing.assert_array_equal(sample(base, 8), pixels[3])
        np.testing.assert_array_equal(sample(base, 12), pixels[7])
    with pytest.raises(RuntimeError, match="context"):
        draw(base, 7)
    manual, _ = preview_shots(tmp_path, **args, overlay=dict(path=ref, source_start_seconds=0))
    assert manual["items"][0]["settings"]["source_start_seconds"] == 0
    with pytest.raises(ValueError, match="peak_frame"):
        preview_shots(tmp_path, **args, overlay=dict(path=ref, peak_frame=14))


def test_overlay_profile_clamps_caches_and_respects_blending(tmp_path):
    from fractions import Fraction

    from clipflow.picture.overlays.overlay_timing import _profile, source_offset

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


def test_personal_visual_across_projects(tmp_path):
    saved = save_custom(Workspace(tmp_path), name="Quiet dusk", fps=30, frames=8,
                    stack={"effects": [{"kind": "flash"}]})
    other = tmp_path / "other"
    other.mkdir()
    video(other)
    second = client(other)
    with pytest.raises(ValueError, match="Missing or oversized custom recipe"):
        load_custom(Workspace(other), key=saved["id"], frames=8, as_stack=True)
    request = dict(recipe_id=saved["id"], description="Soft highlights in the distance", tags=["lantern"])
    from clipflow.picture.effects.custom_recipes import publish_visual

    ws = Workspace(tmp_path)
    assert not publish_visual(ws, request)["reused"]
    assert publish_visual(ws, request)["reused"]
    with pytest.raises(ValueError, match="different metadata"):
        publish_visual(ws, dict(request, tags=[]))
    result, sheets = call(second, "catalog", intent="lantern", category="custom")
    assert sheets and result["items"][0]["id"] == saved["id"]
    assert result["items"][0]["scope"] == "personal"
    assert result["items"][0]["placements"] == ["shot", "transition"]
    shot, _ = preview_shots(other, video="cut.mp4", start_frame=14, duration_frames=12,
                   candidates=[saved["id"]], images=False)
    assert shot["items"][0]["route"] == "stack"
    assert shot["items"][0]["settings"]["effects"][0]["kind"] == "flash"
    preview, _ = preview_shots(other, video="cut.mp4", start_frame=14, duration_frames=12,
                      candidates=[saved["id"]], cut_frame=20)
    assert preview["items"][0]["frames"] == 8
    copy = save_custom(Workspace(other), name="Alias", fps=30, frames=8, stack={"effects": [{"kind": "flash"}]})
    assert copy["id"] == saved["id"] and copy["duplicate_check"]["status"] == "reused"
    assert (other / copy["path"]).is_file()
    path = next((tmp_path / "library/effects/vfx/recipes").glob("*.json"))
    (path.parent.parent / ("a" * 64 + ".json")).write_bytes(b"{}")
    assert call(second, "catalog", images=False)[0]["invalid_custom"] == 0
    path.write_bytes(b"{}")
    assert call(second, "catalog", images=False)[0]["invalid_custom"] == 1


def test_detach_transition_and_reapply(tmp_path):
    saved = save_custom(Workspace(tmp_path), name="Source", fps=30, transition=_slide())
    source = load_custom(Workspace(tmp_path), key=saved["id"], frames=12, after_clip=0)
    step = dict(source["transition"], beat_time=1.1, left_tail=9, right_head=3)
    saved = save_custom(Workspace(tmp_path), name="Slide", fps=30, transition=step, keep_variant=True)
    payload = json.loads((tmp_path / saved["path"]).read_bytes())["transition"]
    assert not {"after_clip", "left_tail", "right_head", "beat_time", "shortage"}.intersection(payload)
    replay = load_custom(Workspace(tmp_path), key=saved["id"], after_clip=4, frames=12)
    assert replay["transition"] == dict(source["transition"], after_clip=4)
    assert replay["required_at_cut"] == dict(left_tail=6, right_head=6)
    step.pop("surface")
    step["track_matte"] = dict(asset_path="matte.png", mode="alpha")
    with pytest.raises(ValueError, match="self-contained"):
        save_custom(Workspace(tmp_path), name="Masked", fps=30, transition=step)


def test_catalog_collapses_exact_treatments_without_losing_ids(editor, tmp_path, monkeypatch):
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    stack = dict(effects=[dict(kind="camera_shake", amplitude=0.023)])
    args = dict(name="Blue", fps=30, frames=10)
    first = save_custom(Workspace(tmp_path), **args, visual=dict(post=stack))
    old = save_custom(Workspace(tmp_path), **args, stack=stack)
    assert first["id"] == old["id"]
    reused = save_custom(Workspace(tmp_path), **dict(args, name="Amber"), stack=stack)
    assert reused["id"] == first["id"] and reused["duplicate_check"]["status"] == "reused"
    second = save_custom(Workspace(tmp_path), **dict(args, name="Amber"), stack=stack, keep_variant=True)
    assert second["id"] != first["id"]
    save_custom(Workspace(tmp_path), **dict(args, fps=60), stack=stack)
    save_custom(Workspace(tmp_path), **dict(args, frames=8), stack=stack)
    data, _ = call(editor, "catalog", category="custom", images=False)
    assert data["total"] == 3
    for item in [first, second]:
        exact, _ = call(editor, "catalog", intent=item["id"], images=False)
        assert exact["items"][0]["id"] == item["id"]
        assert exact["items"][0]["kind"] == "recipe"
        assert load_custom(Workspace(tmp_path), key=item["id"], frames=10, as_stack=True)["stack"]
    with pytest.raises(ValueError):
        save_custom(Workspace(tmp_path), **args, visual=dict(after_clip=0, post=stack))
    with pytest.raises(ValueError):
        save_custom(Workspace(tmp_path), **args, visual=dict(post=stack), stack=stack)


def test_surface_recipe_with_procedural_mask(tmp_path):
    video(tmp_path)
    recipe = dict(
        mode="over", surface=dict(kind="cube_rotation"), wipe=dict(kind="iris_wipe"),
        track_matte=dict(noise=dict(seed=4), mode="luma"), light_wrap=dict(radius=0.04),
        blend_mode="screen", blend_strength=0.4,
    )
    saved = save_custom(Workspace(tmp_path), name="Layered cube", visual=recipe, fps=30, frames=12)
    preview, images = preview_shots(tmp_path, video="cut.mp4", start_frame=14, duration_frames=12,
        candidates=[saved["id"]], cut_frame=20,
    )
    assert images and preview["items"][0]["preview_handles"] == "hold"
    expanded = load_custom(Workspace(tmp_path), key=saved["id"], frames=12, after_clip=0)
    step = dict(expanded["transition"], left_tail=6, right_head=6)
    copy = save_custom(Workspace(tmp_path), name="Layered cube", fps=30, transition=step)
    assert copy["id"] == saved["id"]


def test_python_packages_are_data_and_share_ranking(editor, tmp_path, monkeypatch):
    from clipflow.picture.effects.python.python_library import CustomVFXLibrary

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
    index = effect_index(tmp_path)
    assert "jade() - Jade streaks" in index and "jade" not in effect_index()
    with pytest.raises(ValueError, match="vfx-trust allow"):
        effect(np.zeros((8, 8, 3), np.uint8), "jade", workspace=tmp_path)
    assert item["sdk_transition_roles"] == ["outgoing", "incoming", "post"]
    assert call(editor, "catalog", images=False)[0]["total"] == 11
    other = tmp_path / "other"
    other.mkdir()
    second = client(other)
    personal, _ = call(second, "catalog", intent="Jade streaks", images=False)
    assert personal["items"][0]["scope"] == "personal"
    changed = CustomVFXLibrary(other)
    (other / script.name).write_bytes(script.read_bytes())
    video(other)
    changed.save("jade", keep_variant=True, **dict(args, name="New orbit", source=script.name))
    assert call(second, "catalog", category="python")[0]["total"] == 2
    with pytest.raises(ValueError, match="prepare_python_trial"):
        preview_shots(tmp_path, video="cut.mp4", start_frame=2, duration_frames=6, candidates=[key])
    folder = Path(saved["path"])
    (folder / "preview.mp4").write_bytes(b"changed")
    damaged, _ = call(editor, "catalog", intent=key)
    assert damaged["invalid_custom"] == 1 and damaged["items"][0]["preview"] == "unavailable"
    (folder / "manifest.json").write_text("{}")
    fallback, _ = call(editor, "catalog", intent=key)
    assert fallback["invalid_custom"] == 1 and fallback["items"][0]["scope"] == "personal"


def test_script_reuses_a_saved_effect_by_name_only_while_it_is_approved(tmp_path, monkeypatch):
    from clipflow.picture.effects.python import runtime
    from clipflow.picture.effects.python.python_library import CustomVFXLibrary

    video(tmp_path)
    (tmp_path / "dim.py").write_text(
        "from pydantic import Field\n"
        "from clipflow.core.contracts.effects.custom_vfx import VFXParams\n"
        "class Params(VFXParams):\n    level: float = Field(0.9, ge=0, le=1)\n    tail: int = 3\n"
        "def render(frame, ctx, params):\n"
        "    out = frame.copy()\n    out[..., :3] *= params.level\n    return out\n")
    CustomVFXLibrary(tmp_path).save("dim", source="dim.py", preview="cut.mp4", name="Dim", description="Darken")
    assert "dim(level=0.9, tail=3) - Darken" in effect_index(tmp_path)
    image = np.full((8, 8, 3), 200, np.uint8)
    approved = [True]
    monkeypatch.setattr(runtime, "allowed", lambda *_: approved[0])
    for level, expected in [(0.5, 100), (0.25, 50)]:
        assert (effect(image, "dim", workspace=tmp_path, level=level) == expected).all()
    approved[0] = False
    with pytest.raises(ValueError, match="vfx-trust allow"):
        effect(image, "dim", workspace=tmp_path, level=0.5)
    with pytest.raises(ValueError, match="effect_index"):
        effect(image, "missing", workspace=tmp_path)


def test_python_trial_pins_source_and_window(tmp_path):
    import runpy

    from clipflow.core.contracts.effects.custom_vfx import VFXParams
    from clipflow.picture.effects.preview import read_preview_frames, rgb
    from clipflow.picture.effects.python.python_library import CustomVFXLibrary
    from clipflow.picture.effects.python.python_trials import prepare_python_trial
    from clipflow.sdk import EditSources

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
    replay, _ = preview_shots(tmp_path, **window, candidates=[transported])
    for changed in (True, "1", 1.0000000000000002, 0.999):
        stale = dict(transported, params=dict(transported["params"], compression=changed))
        with pytest.raises(ValueError, match="different preview"):
            preview_shots(tmp_path, **window, candidates=[stale])
    result, images = preview_shots(tmp_path, **window, candidates=[trial, "camera_shake"], movie=True)
    first, second = result["items"]
    assert first["id"] == key and first["max_rgb_delta"] > 100
    assert replay["items"][0]["max_rgb_delta"] == first["max_rgb_delta"]
    assert second["id"] == "camera_shake" and second["max_rgb_delta"] > 0
    assert images and (tmp_path / result["comparison"]).is_file()
    with pytest.raises(ValueError, match="different preview"):
        preview_shots(tmp_path, **dict(window, start_frame=3), candidates=[trial])
    with pytest.raises(ValueError, match="different preview"):
        preview_shots(tmp_path, **window, candidates=[dict(trial, params={"strength": 1})])
    with pytest.raises(ValueError, match="prepared Python trial"):
        preview_shots(tmp_path, **window, candidates=[dict(trial, trial="../bad")])
    path = tmp_path / "output/mcp" / ("python-vfx-" + trial["trial"]) / "trial.rgb"
    frames, _ = read_preview_frames(tmp_path / "cut.mp4", 2, 8)
    export = EditSources(tmp_path, script, fps=30)
    effect = export.python_effect(key, render, Params(**trial["params"]))
    rendered = [
        rgb(effect.apply(frame, i + 2, name="Negate", start_frame=2, frame_count=8))
        for i, frame in enumerate(frames)
    ]
    assert np.stack(rendered).tobytes() == path.read_bytes()
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match="different preview"):
        preview_shots(tmp_path, **window, candidates=[trial])
    script.write_text("def render(frame, ctx, params): return frame")
    with pytest.raises(ValueError, match="source revision"):
        prepare_python_trial(tmp_path, key, render, VFXParams(), **window)


def test_trial_numbers_preserve_large_seeds_and_boolean_types():
    from clipflow.core.files import digest_json
    from clipflow.picture.effects.python.python_trials import _trial_numbers

    def signature(value):
        return digest_json(_trial_numbers({"p": [value]}))

    assert signature(0) == signature(-0.0)
    assert signature(1) == signature(1.0)
    assert signature(True) != signature(1)
    assert signature(2**53) != signature(2**53 + 1)
    assert signature(2**53 + 1) != signature(float(2**53 + 1))


def test_used_recipe_and_duplicate_check(editor, tmp_path, monkeypatch):
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    first = save_custom(Workspace(tmp_path), name="Original slide", fps=60, transition=_slide())
    key = first["id"]
    result, _ = call(editor, "catalog", intent=key, used=[key], images=False)
    assert result["items"][0]["id"] == key and result["items"][0]["used"]
    preset = load_custom(Workspace(tmp_path), key=key, frames=12, after_clip=0)
    saved = save_custom(Workspace(tmp_path), name="Custom pan", fps=30, transition=preset["transition"])
    report = saved["duplicate_check"]
    assert report["compared"] == len(ranking.builtins()) + 1 and report["status"] == "review"
    assert len(report["candidates"]) == 5
    assert report["candidates"][0]["id"] == key
    assert report["candidates"][0]["pixel_match"]
    assert (tmp_path / saved["path"]).is_file()


def test_unsaved_recipes_match_saved_frames(tmp_path, monkeypatch):
    from clipflow.picture.trials import visual_audition as vfx

    video(tmp_path)
    captured = []

    def capture(ws, rows, rate):
        captured.append(np.asarray(rows))
        return "comparison.mp4"

    monkeypatch.setattr(vfx, "_movie", capture)
    raw = _slide()
    raw["surface"]["reverse"] = True
    inline = dict(recipe={k:v for k,v in raw.items() if k!="duration_frames"}, frames=12)
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12, cut_frame=18, movie=True)
    result, images = preview_shots(tmp_path, **args, candidates=[raw, inline, _slide()])
    assert images and result["items"][0]["frames"] == 9
    assert "settings" not in result["items"][0]
    assert result["items"][0]["duplicate_check"]["compared"] == len(ranking.builtins())
    assert result["items"][1]["preview_max_error"] == {"draft-1": 0}
    assert not (tmp_path / ".clipflow-recipes").exists()
    assert np.array_equal(captured[0][1], captured[0][2])
    assert not np.array_equal(captured[0][1], captured[0][3])
    saved = save_custom(Workspace(tmp_path), name="Reverse", fps=30, transition=raw)
    replay, _ = preview_shots(tmp_path, **args, candidates=[saved["id"], {"transition":raw}], include_draft_settings=True)
    assert replay["items"][1]["settings"] == {"transition":raw}
    assert replay["items"][1]["duplicate_check"]["best"]["id"] == saved["id"]
    for row in captured[1][1:]:
        assert np.array_equal(row, captured[0][1])


def test_unsaved_recipe_shot_and_invalid_inputs(tmp_path):
    video(tmp_path)
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12)
    stack = {"effects":[{"kind":"flash"}]}
    shot = {"duration_frames":12, "post":stack}
    data, _ = preview_shots(tmp_path, **args, candidates=[shot, stack])
    assert data["items"][0]["route"] == "stack"
    assert data["items"][0]["max_rgb_delta"] == data["items"][1]["max_rgb_delta"]
    join = dict(duration_frames=12, mode="over", wipe={"kind":"linear_wipe"})
    with pytest.raises(ValueError, match="cut_frame"):
        preview_shots(tmp_path, **args, candidates=[join])
    for bad in [dict(join, unknown=True), dict(recipe=join, frames=5), dict(transition=join, extra=True),
                dict(duration_frames=12), dict(join, track_matte=dict(mode="alpha", asset_path="x.png"))]:
        with pytest.raises(ValueError):
            preview_shots(tmp_path, **args, candidates=[bad], cut_frame=20)
    assert not (tmp_path / ".clipflow-recipes").exists()


def test_semantic_cache_reuses_unchanged_labels(monkeypatch):
    import clipflow.picture.effects.search.encoder as encoder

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

    (tmp_path / "data/overlays").mkdir(parents=True)
    Image.new("RGBA", (160, 90), (0, 255, 0, 90)).save(tmp_path / "data/overlays/wash.png")
    monkeypatch.setattr(ranking, "lexical", lambda *_: [])

    for i in range(3):
        save_custom(Workspace(tmp_path), name=f"Fade {i}", fps=30, frames=10,
             stack=dict(effects=[dict(kind="opacity", value=0.2 * (i + 1))]))

    def order(cards, query):
        layer = [i for i, c in enumerate(cards) if c.route == "overlay"]
        rest = [i for i, c in enumerate(cards) if c.route in {"stack", "transition"}]
        index = 7 if query == "near" else 13
        return rest[:index] + layer + rest[index : index + 6]

    monkeypatch.setattr(ranking, "semantic", order)
    first, _ = call(editor, "catalog", intent="near", images=False)
    assert first["items"][3]["path"] == "shared:overlays/wash.png"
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
        assert ids[3] == "shared:overlays/wash.png"
    for opts in [
        dict(intent="far"),
        dict(intent="near", types=["vfx"]),
        dict(intent="near", used=["shared:overlays/wash.png"]),
    ]:
        data, _ = call(editor, "catalog", images=False, **opts)
        assert "layer_trials" not in data


def test_combined_trial_blends_after_effect(tmp_path, monkeypatch):
    from PIL import Image

    from clipflow.picture.trials import visual_audition as vfx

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
    out, images = preview_shots(tmp_path, combine=True, movie=True, **opts)
    assert len(images) == 1 and len(seen) == 4
    assert out["items"][-1]["components"] == [1, 2]
    assert out["items"][1]["settings"]["start_frame"] == 5
    raw, fx, layer, both = [np.asarray(row, dtype="f") for row in seen]
    assert not np.array_equal(raw, fx)
    np.testing.assert_allclose(layer, raw * (127 / 255) + [0, 128, 0], atol=1)
    np.testing.assert_allclose(both, fx * (127 / 255) + [0, 128, 0], atol=1)
    assert not np.array_equal(layer, both)
    plain, _ = preview_shots(tmp_path, **opts)
    assert plain["items"] == out["items"][:2]
    for change in [
        dict(candidates=["zoom_blur"]),
        dict(overlay=None),
        dict(candidates=["blend:normal", "blend:screen"]),
        dict(candidates=["zoom_blur", "flash"]),
    ]:
        with pytest.raises(ValueError, match="combine"):
            preview_shots(tmp_path, combine=True, **{**opts, **change})


def _zoom_layer(tmp_path, monkeypatch, mode, color):
    from PIL import Image

    video(tmp_path)
    layer = tmp_path / "data/overlays/zoom_blur.png"
    layer.parent.mkdir(parents=True)
    Image.new(mode, (160, 90), color).save(layer)
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    return layer


def test_shot_audition_by_intent(tmp_path, monkeypatch):
    video(tmp_path)
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    args = dict(video="cut.mp4", start_frame=0, duration_frames=5)
    shot = audition(tmp_path, **args, intent="zoom_blur")
    assert 1 <= len(shot["items"]) <= 2
    assert shot["items"][0]["id"] == "zoom_blur"
    assert shot["sheets"][0].startswith(b"\xff\xd8")
    with pytest.raises(ValueError, match="explicit candidates"):
        audition(tmp_path, **args, intent="zoom_blur", cut_frame=2)
    with pytest.raises(ValueError, match="intent"):
        audition(tmp_path, **args)


def test_audition_reads_one_bare_effect_as_a_stack(tmp_path):
    video(tmp_path)
    candidate = {"kind": "zoom_blur", "amount": 0.1}
    bare = audition(tmp_path, "cut.mp4", 0, 6, [candidate])
    assert bare == audition(tmp_path, "cut.mp4", 0, 6, [{"effects": [candidate]}])


def test_mcp_catalog_passes_explicit_page_to_python_audition(editor, tmp_path, monkeypatch):
    from clipflow import sdk

    _zoom_layer(tmp_path, monkeypatch, "RGBA", (22, 233, 180, 120))
    recorder = _recorder(tmp_path, "demo", fps=24)
    page, _ = call(editor, "catalog", intent="zoom_blur", images=False)
    opts = dict(video="cut.mp4", start_frame=2, duration_frames=5, candidates=["zoom_blur", "flash"])
    expected, sheets = preview_shots(tmp_path, **opts, catalog_page=page)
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
    from clipflow.core.contracts.effects.effect_stack import EffectStack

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


def test_automatic_layer_uses_only_the_supplied_page(editor, tmp_path, monkeypatch):
    upper = _zoom_layer(tmp_path, monkeypatch, "RGBA", (0, 255, 0, 160))
    args = dict(video="cut.mp4", start_frame=2, duration_frames=5, candidates=["zoom_blur"])
    original, _ = preview_shots(tmp_path, **args)
    found, _ = call(editor, "catalog", intent="zoom_blur", images=False)
    args["catalog_page"] = found
    assert found["layer_trials"][0]["candidates"][0] == "zoom_blur"
    data, pictures = preview_shots(tmp_path, **args)
    assert data["automatic_layer"] == dict(status="compared", path="shared:overlays/zoom_blur.png")
    assert len(pictures) == 1 and len(data["items"]) == 3
    assert data["items"][0] == original["items"][0]
    assert data["items"][1]["settings"]["path"] == data["automatic_layer"]["path"]
    assert not (tmp_path / ".clipflow-library/visual-media").exists()
    assert preview_shots(tmp_path, combine=False, **args)[0] == original
    assert preview_shots(tmp_path, images=False, **args)[0] == original
    assert len(preview_shots(tmp_path, **dict(args, candidates=["flash"]))[0]["items"]) == 1
    for keys, selected in [(["zoom_blur", "flash"], 1), (["flash", "zoom_blur", "camera_shake"], 2)]:
        opts = dict(args, candidates=keys)
        plain, _ = preview_shots(tmp_path, combine=False, **opts)
        multi, _ = preview_shots(tmp_path, **opts)
        assert multi["items"][:-2] == plain["items"]
        assert multi["items"][-1]["components"] == [selected, len(keys) + 1]
        assert multi["items"][-1]["id"] == data["items"][-1]["id"]
        assert multi["items"][-1]["max_rgb_delta"] == data["items"][-1]["max_rgb_delta"]
        assert multi["automatic_layer"] == data["automatic_layer"]
    assert preview_shots(tmp_path, **dict(args, catalog_page=None))[0] == original
    upper.unlink()
    fallback, _ = preview_shots(tmp_path, **args)
    assert fallback["automatic_layer"]["status"] == "unavailable"
    assert fallback["items"] == original["items"]
    args["catalog_page"], _ = call(editor, "catalog", intent="zoom_blur", types=["vfx"], images=False)
    assert preview_shots(tmp_path, **args)[0] == original


def test_auto_layer_follows_alternate_stack_and_preserves_manual_options(editor, tmp_path, monkeypatch):
    from PIL import Image

    video(tmp_path)
    (tmp_path / "data/overlays").mkdir(parents=True)
    Image.new("RGB", (160, 90), "orange").save(tmp_path / "data/overlays/sparks.jpg")

    def order(cards, query):
        ids = [c.key for c in cards]
        return [ids.index(key) for key in ("shared:overlays/sparks.jpg", "transform", "zoom_blur")]

    monkeypatch.setattr(ranking, "semantic", order)
    monkeypatch.setattr(ranking, "lexical", lambda *_: [])
    page, _ = call(editor, "catalog", intent="fast rush", images=False)
    assert page["layer_trials"][0]["candidates"][0] == "transform"
    args = dict(video="cut.mp4", start_frame=10, duration_frames=6, catalog_page=page)
    result, _ = preview_shots(tmp_path, candidates=["zoom_blur"], **args)
    assert result["automatic_layer"]["status"] == "compared"
    assert [i["id"] for i in result["items"]] == ["zoom_blur", "blend:normal", "zoom_blur + blend:normal"]
    assert not (tmp_path / ".clipflow-library/visual-media").exists()
    pair = dict(
        candidates=["zoom_blur", "blend:screen"],
        overlay={**page["layer_trials"][0]["overlay"], "opacity": 0.27},
        **args,
    )
    separate, _ = preview_shots(tmp_path, combine=False, **pair)
    combined, _ = preview_shots(tmp_path, **pair)
    assert combined["automatic_layer"]["status"] == "compared"
    assert combined["items"][:2] == separate["items"]
    assert combined["items"][2]["id"] == "zoom_blur + blend:screen"
    explicit, _ = preview_shots(tmp_path, combine=True, **pair)
    assert combined["items"] == explicit["items"]
    manual, _ = preview_shots(tmp_path, candidates=["zoom_blur", "blend:screen"],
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
        assert "automatic_layer" not in preview_shots(tmp_path, **args, **option)[0]


def test_first_search_answers_by_words_while_the_model_loads(editor, monkeypatch):
    from threading import Event

    from clipflow.agent.mcp.actions import vfx as interface

    loaded = Event()

    def slow(cards, query):
        assert loaded.wait(20)
        return []

    monkeypatch.setattr(ranking, "semantic", slow)
    assert 0 <= interface.LOAD_SECONDS <= 0.05
    try:
        page, _ = call(editor, "catalog", intent="flash", images=False)
        assert (page["mode"], page["semantic"]) == ("bm25", "loading") and page["items"]
        assert page["next"].startswith("Ranked by words only")
        assert "semantic" not in call(editor, "catalog", images=False)[0]
    finally:
        loaded.set()
    ranking._warming.join(20)
    page, _ = call(editor, "catalog", intent="flash", images=False)
    assert page["mode"] == "hybrid" and "semantic" not in page


def test_failed_model_load_does_not_hold_back_later_searches(tmp_path, monkeypatch):
    def missing(*_):
        raise OSError("No weights")

    monkeypatch.setattr(ranking, "semantic", missing)
    cards = [ranking.Card("flash", "stack", "stack", "flash")]
    assert ranking.semantic_ready(Workspace(tmp_path), cards, 20)
    assert ranking.workspace_rank(Workspace(tmp_path), cards, "flash")[1] == "bm25"
