"""Exercise compact handoffs, media delivery and delegated approvals."""

import asyncio
import base64
import json
import sys
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clipflow.agent.mcp.routes import ACTIONS
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace

pytest.importorskip("mcp")
from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError


def call(server, name, **args):
    reply = asyncio.run(server.call_tool(name, args))
    return json.loads(reply[0].text)


@pytest.fixture
def server(tmp_path):
    return create_server(SimpleNamespace(workspace=Workspace(tmp_path)))


def test_context_prepares_sound_search_but_status_does_not(tmp_path, monkeypatch):
    from clipflow.sound.sfx import sound_cues, sound_search

    ws = Workspace(tmp_path)
    ws.detached_sfx = True
    server = create_server(SimpleNamespace(workspace=ws))
    prepare = Mock()
    monkeypatch.setattr(sound_search, "warm_up", prepare)
    monkeypatch.setattr(sound_cues, "index_sfx", Mock(return_value={"state": "idle"}))
    call(server, "design_sound", action="index", options={})
    prepare.assert_not_called()
    call(server, "project_context", guide_for="design_sound")
    prepare.assert_called_once_with(ws)


def test_sound_status_remembers_only_successful_search_folders(server, monkeypatch, tmp_path):
    from clipflow.sound.sfx import sound_cues

    search = Mock(return_value={"items": []})
    control = Mock(return_value={"state": "idle"})
    monkeypatch.setattr(sound_cues, "rank_sfx", search)
    monkeypatch.setattr(sound_cues, "index_sfx", control)
    call(server, "design_sound", options={"query": "gate", "folders": ["shared:sfx"]})
    for options in [{"op": "status"}, {}]:
        call(server, "design_sound", action="index", options=options)
        assert control.call_args.args[1:] == (["shared:sfx"], "status")
    call(server, "design_sound", action="index", options={"action": "status", "folders": ["other"]})
    assert control.call_args.args[1:] == (["other"], "status")
    other = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))
    call(other, "design_sound", action="index", options={})
    assert control.call_args.args[1:] == (None, "status")
    with pytest.raises(ToolError, match="only one"):
        call(server, "design_sound", action="index", options={"action": "start", "op": "status"})


def test_compact_review_windows_and_aliases(server, monkeypatch):
    from clipflow.agent.mcp.render_review import RenderReview

    seen = []

    async def capture(self, jobs, actions, action, options):
        seen.append(options)
        return []

    monkeypatch.setattr(RenderReview, "sample", capture)
    for field in ("duration", "end"):
        seen.clear()
        args = {"path": "cut.mp4", "start": 0, field: 13.08}
        asyncio.run(server.call_tool("review_edit", dict(action="listen", options=args)))
        assert len(seen) == 3
        assert seen[0]["start"] == 0 and seen[-1]["end"] == 13.08
        assert all(x["end"] - x["start"] <= 5 for x in seen)
        assert all(a["end"] == b["start"] for a, b in zip(seen, seen[1:]))
    frames = {"path": "cut.mp4", "seconds": [11.83, 11.96]}
    asyncio.run(server.call_tool("review_edit", dict(action="frames", options=frames)))
    assert seen[-1] == {"video": "cut.mp4", "timestamps": [11.83, 11.96]}
    with pytest.raises(ToolError, match="only one"):
        call(server, "review_edit", action="frames", options=dict(frames, video="other.mp4"))
    with pytest.raises(ToolError, match="15 seconds"):
        call(server, "review_edit", action="listen", options=dict(args, end=16))


def test_segment_generates_distinct_mask_ids(server, monkeypatch):
    from clipflow.picture.segmentation import layer_masks

    monkeypatch.setattr(layer_masks, "segment", lambda ws, video, mask_id, *args: {"mask_id": mask_id})
    opts = dict(video="a.mp4", start_frame=0, duration_frames=12, seed_frame=0, box=[1, 2, 10, 20])
    ids = [call(server, "compose_layers", action="segment", options=opts)["mask_id"] for _ in range(2)]
    assert all(ids) and ids[0] != ids[1]


@pytest.fixture
def tracked(tmp_path, monkeypatch):
    """Save a real mask of a moving box without loading SAM."""
    import subprocess
    from fractions import Fraction

    import numpy as np

    from clipflow.picture.segmentation import layer_masks
    from clipflow.picture.segmentation.storage import MaskRevision

    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=24", "-frames:v", "12",
                    str(tmp_path / "shot.mp4")], check=True)

    def segment(ws, video, mask_id, start, count, seed, box, positive, negative, model, previous=None, **settings):
        masks = np.zeros((count, 1080, 1920), np.uint8)
        for index, mask in enumerate(masks):
            mask[300:800, 100 * index:100 * index + 400] = 255
            x = 100 * index + 100
            mask[400:404, x:x + 4] = 0
            mask[500:520, x:x + 20] = 0
        store = layer_masks.registry(ws)
        track = store.storage.save(MaskRevision(tuple(masks)), source_id=video, start_frame=start, fps=Fraction(24))
        recipe = {"source_version": previous.version} if previous else {}
        return {"mask_id": mask_id, **store.register(mask_id, track, "sam2", recipe).model_dump(mode="json")}

    monkeypatch.setattr(layer_masks, "segment", segment)
    return dict(video="shot.mp4", start_frame=2, duration_frames=8, seed_frame=2, box=[200, 300, 600, 800], mask_id="box")


def test_segment_reply_carries_the_sheet_of_a_separate_sequence_call(server, tracked):
    from PIL import Image

    def compose(action, **options):
        return asyncio.run(server.call_tool("compose_layers", dict(action=action, options=options)))

    plain = compose("segment", **tracked)
    assert [part.type for part in plain] == ["text"]
    later = compose("sequence", mask_id="box")
    saved, note, picture = compose("segment", **tracked, sheet=True)
    first, second = json.loads(plain[0].text), json.loads(saved.text)
    # The first reply of a session also carries the opening guidance.
    assert {key: first[key] for key in ("mask_id", "track", "generator", "recipe")} == {
        key: second[key] for key in ("mask_id", "track", "generator", "recipe")}
    assert (first["version"], second["version"]) == (1, 2)
    assert json.loads(note.text)["frames"] == json.loads(later[0].text)["frames"]
    sizes = [Image.open(BytesIO(base64.b64decode(part.data))).size for part in (later[1], picture)]
    assert sizes == [(1600, 408)] * 2
    print("Mask sheet bytes", len(base64.b64decode(picture.data)))
    for frame in json.loads(note.text)["frames"]:
        assert frame["enclosed_gaps"] == dict(count=2, min_px=16, max_px=400)
    fixed, delta, comparison = compose("refine", mask_id="box", cleanup={"fill_holes_px": 16}, sheet=True)
    assert json.loads(fixed.text)["version"] == 3
    assert json.loads(delta.text)["compare_to"] == 2
    for frame in json.loads(delta.text)["frames"]:
        assert frame["added_px"] == 16 and frame["lost_px"] == 0
        assert frame["enclosed_gaps"] == dict(count=1, min_px=400, max_px=400)
    assert comparison.data == compose("sequence", mask_id="box", compare_to=2)[1].data
    corrected, note, picture = compose("correct", mask_id="box", frame=2, box=tracked["box"], version=1, sheet=True)
    assert json.loads(corrected.text)["version"] == 4
    assert json.loads(note.text)["compare_to"] == 1
    assert picture.data == compose("sequence", mask_id="box", compare_to=1)[1].data


def test_guides_cover_mask_repair_and_export_checks(server):
    guides = call(server, "project_context", guides=["@masks"])["guides"]
    assert len(guides) == 7 and all("error" not in value for value in guides.values())
    assert "fill_holes_px" in str(guides["compose_layers.refine.MatteCleanup"])
    for action in ("segment", "correct", "refine"):
        assert "sheet" in str(guides["compose_layers." + action])
    for action in ("project", "changes", "timeline", "enhance"):
        guide = call(server, "project_context", guide_for="export_edit", action=action)
        assert set(guide["options"]["properties"]["check"]["properties"]) == {"frames", "sync", "measure"}


def test_segment_reports_the_saved_mask_when_its_sheet_fails(server, tracked, monkeypatch):
    from clipflow.picture.segmentation import layer_masks

    monkeypatch.setattr(layer_masks, "inspect_sequence", Mock(side_effect=OSError("decoder")))
    saved, note = asyncio.run(server.call_tool("compose_layers", dict(action="segment", options=dict(tracked, sheet=True))))
    assert json.loads(saved.text)["mask_id"] == "box" and "sequence" in note.text
    assert call(server, "compose_layers", action="masks", options={})["masks"][0]["active_version"] == 1


def test_server_instructions_cover_delivery_and_public_tools(server):
    from clipflow.agent.mcp.advice import SERVER_INSTRUCTIONS

    assert server.instructions == SERVER_INSTRUCTIONS
    opening = server.instructions.split("\n", 1)[0]
    for part in ("project_context first", "dialogue", "ambience", "sound design", "motion", "color", "unless the user says"):
        assert part in opening
    for tool in asyncio.run(server.list_tools()):
        assert tool.name in server.instructions


def test_vfx_guide_to_export_changes_only_target_frames(tmp_path):
    import numpy as np

    av = pytest.importorskip("av")
    with av.open(str(tmp_path / "cut.mp4"), "w") as stream:
        track = stream.add_stream("libx264", rate=30)
        track.width, track.height = 160, 90
        picture = np.zeros((90, 160, 3), np.uint8)
        picture[32:65, 48:113] = 255
        for _ in range(42):
            stream.mux(track.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        stream.mux(track.encode())

    editor = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))
    example = call(editor, "project_context", guide_for="compose_layers")["vfx"]["example"]
    plan = call(editor, "compose_layers", **example)
    result = call(editor, "export_edit", action="timeline", options={
        "composition": plan["composition"], "profile": "ffv1", "include_audio": False,
    })
    assert result["vfx_layers"] == [
        {"layer_id": "contact", "start_frame": 30, "end_frame_exclusive": 36, "effects": ["camera_shake"]}
    ]
    with av.open(str(tmp_path / result["video"])) as video:
        frames = [f.to_ndarray(format="gray") for f in video.decode(video=0)]
    assert len(frames) == 42
    assert any(not np.array_equal(f, frames[0]) for f in frames[30:36])
    assert all(np.array_equal(f, frames[0]) for f in frames[:30] + frames[36:])


def test_advanced_actions_and_schema_budget(server):
    async def run():
        tools = await server.list_tools()
        assert len(tools) == 15
        # Annotations are approval hints for the client, not instructions for the agent.
        text = (t.model_dump_json(exclude_none=True, exclude={"annotations"}) for t in tools)
        # Every session pays for these texts. Raise the limit only for a tool the agent needs.
        assert sum(map(len, text)) < 16600
        for group, routes in ACTIONS.items():
            names = await server.call_tool("project_context", {"guide_for": group})
            listed = json.loads(names[0].text)["actions"]
            assert set(routes).issubset(listed)
            for action in listed:
                reply = await server.call_tool("project_context", {"guide_for": group, "action": action})
                assert "properties" in json.loads(reply[0].text)["options"]

    asyncio.run(run())


def test_trial_checks_and_previous_chapters():
    jobs = Mock()
    server = create_server(jobs)
    request = dict(video="a.mp4", audio="a.wav", brief="Turn", chapters=[dict(music_start=0, duration=8, source=[0, 9])] * 2)
    with pytest.raises(ToolError, match="index"):
        call(server, "plan_cut", **request, trial_chapter=-1)
    with pytest.raises(ToolError, match="require trial"):
        call(server, "plan_cut", **request, previous=[])
    with pytest.raises(ToolError, match="Extra inputs"):
        call(server, "plan_cut", **request, trial_chapter=0, timing={"video": "another.mp4"})
    jobs.plan_song.assert_not_called()
    jobs.plan_song.return_value = {"status": "draft"}
    assert call(server, "plan_cut", **request, trial_chapter=1)["status"] == "draft"
    jobs.try_cut.assert_not_called()
    jobs.plan_song.return_value = {"status": "ok", "chapters": [{}, {"music_start": 8, "duration": 3}]}
    jobs.try_cut.return_value = {"plan": "new", "sheets": [b"sample"], "next": "check_cut"}
    result = call(server, "plan_cut", **request, trial_chapter=1, previous=["a"], timing={"cut_times": [9]})
    jobs.try_cut.assert_called_once_with("a.mp4", None, None, "a.wav", 8, 3, previous=["a"], cut_times=[9])
    assert result["plan"] == "new"


def test_preview_and_review_keep_trial_identity():
    jobs = Mock()
    server = create_server(jobs)
    jobs.apply_cut.return_value = dict(state="done", plan="rendered", look_final_args={"plans": ["a", "b"]})
    preview = call(server, "preview_edit", plans=["a", "b"], source_effects=False)
    jobs.apply_cut.assert_called_once_with(None, False, plans=["a", "b"], keep=None, duck_db=None)
    jobs.look_final.return_value = dict(status="look", ask="look_final", sheets=[b"frame"])
    frame = call(server, "review_edit", **preview["review_args"])
    assert frame["ask"] == "review_edit"
    jobs.look_final.assert_called_once_with(None, ["a", "b"], None)
    with pytest.raises(ToolError, match="options alone"):
        call(server, "review_edit", action="listen", plan="a")


@pytest.mark.parametrize("engine", ["blender"])
def test_graphics_approval_cannot_be_bypassed(tmp_path, server, monkeypatch, engine):
    from clipflow.core import paths as graphics_paths

    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / ("scene.py" if engine == "blender" else "index.html")).write_bytes(b"test")
    monkeypatch.setenv("CLIPFLOW_BLENDER_EXE", sys.executable)
    monkeypatch.setattr(graphics_paths, "hyperframes_paths", lambda: (sys.executable, sys.executable))
    seen = []

    async def decline(self, message, schema):
        seen.append(message)
        return SimpleNamespace(action="decline", data=None)

    monkeypatch.setattr(Context, "elicit", decline)
    args = dict(engine=engine, scene="scene", source_id="title", width=64, height=36, fps_num=24, duration_frames=4)
    with pytest.raises(ToolError, match="unknown"):
        call(server, "design_graphics", action="render", options=dict(args, trusted=True))
    assert not seen
    assert call(server, "design_graphics", action="render", options=args) == {
        "status": "cancelled", "reason": "confirmation_declined"
    }
    assert len(seen) == 1 and "SHA-256" in seen[0]


def test_unknown_action_and_invalid_arguments(server):
    with pytest.raises(ToolError, match="Unknown"):
        call(server, "compose_layers", action="render_graphics", options={})
    with pytest.raises(ToolError, match="missing"):
        call(server, "design_sound", action="search", options={})
    with pytest.raises(ToolError, match="ten seconds"):
        call(server, "prepare_audio", options=dict(path="v", start=0, end=11))
    with pytest.raises(ToolError, match="Environment"):
        call(server, "prepare_audio", options=dict(path="v", start=0, end=1, model="demucs"))
    with pytest.raises(ToolError, match="30 seconds"):
        call(server, "explore_motion", action="compare", options=dict(video="v", audio="a", start=0, end=16))


def test_compare_source_and_place_one_voice_without_bed(tmp_path, server, monkeypatch):
    import numpy as np
    import soundfile as sf

    from clipflow.editing.review import compact_candidates as candidates

    stems = {}
    for i, name in enumerate(("original", "speech", "demucs_vocals", "effects", "context")):
        stems[name] = name + ".wav"
        sf.write(tmp_path / stems[name], np.random.default_rng(i).normal(0, .01, (24000, 2)), 48000)
    monkeypatch.setattr(candidates, "separate_audio", lambda *args: dict(stems=stems, samples=24000, sample_rate=48000))
    options = dict(path="original.wav", start=0, end=.5, bed="context.wav")
    media = asyncio.run(server.call_tool("prepare_audio", {"options": options}))
    takes = json.loads(media[0].text)["takes"]
    assert [t["name"] for t in takes] == ["Original", "BandIt", "Demucs"]
    assert len([x for x in media if x.type == "audio" and base64.b64decode(x.data).startswith(b"RIFF")]) == 3
    long = dict(original="long.wav")
    sf.write(tmp_path / "long.wav", np.random.default_rng(9).normal(0, .01, (7 * 48000, 2)), 48000)
    monkeypatch.setattr(candidates, "separate_audio", lambda *args: dict(stems=long, samples=7 * 48000, sample_rate=48000))
    media = asyncio.run(server.call_tool("prepare_audio", {"options": dict(path="original.wav", start=0, end=7)}))
    heard = [sf.info(BytesIO(base64.b64decode(x.data))).duration for x in media if x.type == "audio"]
    assert heard == pytest.approx([5, 2])
    track = dict(name="bed", role="ambience", events=[dict(path="context.wav", at=0, duration=.5)])
    mix = call(server, "mix_audio", options=dict(plan=dict(duration=2, tracks=[track])))
    args = dict(path=mix["plan"], expected_version=mix["audio_lock"]["version"], take=takes[2]["audio_lock"], at=1)
    with pytest.raises(ToolError, match="conflict"):
        call(server, "mix_audio", action="place", options=dict(args, expected_version="stale"))
    changed = dict(args["take"], master_sha256="0" * 64)
    with pytest.raises(ToolError, match="master has changed"):
        call(server, "mix_audio", action="place", options=dict(args, take=changed))
    placed = call(server, "mix_audio", action="place", options=args)
    child = json.loads((tmp_path / placed["path"]).read_text())
    assert [t["name"] for t in child["tracks"]] == ["bed", "Demucs", "Environment"]
    assert child["tracks"][1]["events"][0]["at"] == 1
    assert len(json.loads((tmp_path / mix["plan"]).read_text())["tracks"]) == 1
    assert call(server, "mix_audio", options=dict(plan=placed["path"]))["audio_lock"]


def test_motion_keeps_other_takes_if_interpolation_unavailable(server, monkeypatch):
    from clipflow.editing.project import time_map_render

    def render(ws, plan, width, height, fps):
        if plan.clips[0].interpolation == "film":
            raise ValueError("weights unavailable")
        return {"duration": plan.music_end - plan.music_start}

    monkeypatch.setattr(time_map_render, "render_time_map", render)
    options = dict(video="a", audio="b", start=3, end=4, interpolation="film")
    result = call(server, "explore_motion", action="compare", options=options)
    normal, slow, interpolated = result["takes"]
    assert (normal["duration"], slow["duration"]) == (1, 2)
    assert interpolated["error"] == "weights unavailable"


def test_compact_owns_handlers_without_another_server(monkeypatch, tmp_path):
    from mcp.server.fastmcp import FastMCP

    from clipflow.agent.mcp.server import create_server

    instances = []
    init = FastMCP.__init__

    def count(instance, *args, **kwargs):
        instances.append(instance)
        init(instance, *args, **kwargs)

    monkeypatch.setattr(FastMCP, "__init__", count)
    editor = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))

    async def check():
        async with editor.settings.lifespan(editor):
            assert len(await editor.list_tools()) == 15
            await editor.call_tool("project_context", {"guide_for": "design_sound", "action": "search"})

    asyncio.run(check())
    assert instances == [editor]


def test_private_operation_schemas_match_previous_contract(tmp_path):
    from clipflow.agent.mcp.routes import RoutedActions
    from tests.helpers.operations_server import create_server

    async def check():
        jobs = SimpleNamespace(workspace=Workspace(tmp_path))
        reference = {tool.name: tool for tool in await create_server(jobs).list_tools()}
        actions = RoutedActions(jobs)
        async with actions.lifespan(None):
            for group, routes in ACTIONS.items():
                for action, name in routes.items():
                    current = await actions.describe(group, action)
                    if name in ("visual_catalog", "audition_visual", "index_assets", "overlay_source", "save_graphics"):
                        assert name not in reference and group == "compose_layers"
                        assert current["options"]["properties"] and current["description"]
                        continue
                    assert current["options"] == reference[name].inputSchema
                    assert current["description"] == reference[name].description

    asyncio.run(check())


def test_agent_writes_and_corrects_its_own_effect(server):
    guide = json.loads(asyncio.run(server.call_tool("project_context", {
        "guide_for": "compose_layers", "action": "pixel_code"}))[0].text)
    code = guide["examples"]["red_light"]
    options = dict(code=code, params={"strength": 1.2}, width=128, height=72)
    checked = call(server, "compose_layers", action="pixel_code", options=options)
    assert checked["valid"] and checked["passes"] == ["pick", "blur", "add"] and checked["ms_per_frame"] > 0
    with pytest.raises(ToolError, match="Line 3: glow is not available"):
        call(server, "compose_layers", action="pixel_code", options=dict(
            code="def p(x, y, src):\n    r, g, b = src(x, y)\n    return glow(r), g, b\ndef effect(src):\n    return p(src)"))
