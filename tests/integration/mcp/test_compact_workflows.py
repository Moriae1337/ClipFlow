"""Exercise compact handoffs, media delivery and delegated approvals."""

import asyncio
import base64
import json
from io import BytesIO
from unittest.mock import Mock

import pytest

from clipflow.agent.mcp.routes import ACTIONS
from clipflow.core.workspace import Workspace
from tests.helpers.compact import client
from tests.helpers.compact import report as call

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


def test_sound_search_requires_explicit_action(editor, monkeypatch):
    rank = Mock(return_value={"results": [{"path": "click.wav"}]})
    monkeypatch.setattr("clipflow.sound.sfx.sound_cues.rank_sfx", rank)
    options = dict(query="metal click", folders=["sfx"], tags=["metal"])
    with pytest.raises(ToolError, match="separate"):
        call(editor, "prepare_audio", options=options)
    rank.assert_not_called()
    assert call(editor, "prepare_audio", action="search", options=options) == rank.return_value
    assert rank.call_args.args[1:] == ("metal click", ["sfx"], 5, False, ["metal"])
    assert {"index", "source", "publish"}.isdisjoint(ACTIONS["prepare_audio"])


def test_segment_generates_distinct_mask_ids(editor, monkeypatch):
    from clipflow.picture.segmentation import layer_masks

    monkeypatch.setattr(layer_masks, "segment", lambda ws, video, mask_id, *args, ranked: {"mask_id": mask_id, "ranked": ranked})
    opts = dict(video="a.mp4", start_frame=0, duration_frames=12, seed_frame=0, box=[1, 2, 10, 20])
    first = call(editor, "edit_visuals", action="segment", options=opts)
    second = call(editor, "edit_visuals", action="segment", options=dict(opts, ranked=True))
    assert first["mask_id"] and second["mask_id"] and first["mask_id"] != second["mask_id"]
    assert first["ranked"] is False and second["ranked"] is True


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


def test_segment_reply_carries_the_sheet_of_a_separate_sequence_call(editor, tracked):
    from PIL import Image

    def compose(action, **options):
        return asyncio.run(editor.call_tool("edit_visuals", dict(action=action, options=options)))

    plain = compose("segment", **tracked)
    assert [part.type for part in plain] == ["text"]
    later = compose("sequence", mask_id="box")
    saved, note, picture = compose("segment", **tracked, sheet=True)
    first, second = json.loads(plain[0].text), json.loads(saved.text)
    assert {key: first[key] for key in ("mask_id", "track", "generator", "recipe")} == {
        key: second[key] for key in ("mask_id", "track", "generator", "recipe")}
    assert (first["version"], second["version"]) == (1, 2)
    frames = json.loads(note.text)["frames"]
    assert frames == json.loads(later[0].text)["frames"]
    sizes = [Image.open(BytesIO(base64.b64decode(part.data))).size for part in (later[1], picture)]
    assert sizes == [(1600, 408)] * 2
    for frame in frames:
        assert frame["enclosed_gaps"] == dict(count=2, min_px=16, max_px=400)
    corrected, note, picture = compose("correct", mask_id="box", frame=2, box=tracked["box"], version=1, sheet=True)
    assert json.loads(corrected.text)["version"] == 3
    assert json.loads(note.text)["compare_to"] == 1
    assert picture.data == compose("sequence", mask_id="box", compare_to=1)[1].data


def test_segment_reports_the_saved_mask_when_its_sheet_fails(editor, tracked, monkeypatch):
    from clipflow.picture.segmentation import layer_masks

    monkeypatch.setattr(layer_masks, "inspect_sequence", Mock(side_effect=OSError("decoder")))
    saved, note = asyncio.run(editor.call_tool("edit_visuals", dict(action="segment", options=dict(tracked, sheet=True))))
    assert json.loads(saved.text)["mask_id"] == "box" and "sequence" in note.text
    assert json.loads(saved.text)["version"] == 1


def test_mask_inventory_and_pinned_frame(editor, tracked, tmp_path):
    from PIL import Image

    from clipflow.picture.segmentation import layer_masks

    call(editor, "edit_visuals", action="segment", options=tracked)
    call(editor, "edit_visuals", action="correct", options=dict(mask_id="box", frame=2, box=tracked["box"]))
    ws = Workspace(tmp_path)
    record, = layer_masks.registry(ws).list_masks()
    assert record.id == "box" and record.active_version == 2
    first, second = record.model_dump(mode="json")["versions"]
    assert second["recipe"]["source_version"] == first["version"] == 1
    images = layer_masks.inspect_frame(ws, "box", 3, 1)
    assert len(images) == 2
    assert all(Image.open(BytesIO(data)).size == (1920, 1080) for data in images)


def test_server_instructions_prioritize_scripts_and_direct_delivery(editor):
    from clipflow.agent.mcp.advice import SERVER_INSTRUCTIONS

    assert editor.instructions == SERVER_INSTRUCTIONS
    opening = editor.instructions.split("\n", 1)[0]
    for part in ("INDEX.md", "scripts", "interpolation", "stem separation", "segmentation", "final picture and sound"):
        assert part in opening
    assert 'Deliver the finished file directly' in editor.instructions
    assert "sdk" not in editor.instructions and len(editor.instructions) < 600


def test_removed_visual_actions_are_unreachable(editor):
    for action in ("animate", "stack", "effects_at", "extract_recipe", "enhancement_models", "activate",
                   "combine", "key", "refine", "grade", "styles", "style", "components", "component", "recipes"):
        with pytest.raises(ToolError, match="Unknown edit_visuals action"):
            call(editor, "edit_visuals", action=action, options={})


def test_visual_actions_omit_retired_actions():
    assert set(ACTIONS["edit_visuals"]) == {
        "catalog", "segment", "correct", "sequence", "render", "enhance", "compare_enhancement",
    }


def test_advanced_actions_and_schema_budget(editor):
    async def run():
        tools = await editor.list_tools()
        assert len(tools) == 4
        # Annotations are approval hints for the client, not instructions for the agent.
        text = (t.model_dump_json(exclude_none=True, exclude={"annotations"}) for t in tools)
        # Every session pays for these texts. Raise the limit only for a tool the agent needs.
        assert sum(map(len, text)) < 5000

    asyncio.run(run())


def test_unknown_action_and_invalid_arguments(editor):
    with pytest.raises(ToolError, match="Unknown"):
        call(editor, "edit_visuals", action="render_graphics", options={})
    with pytest.raises(ToolError, match="missing"):
        call(editor, "prepare_audio", action="search", options={})
    with pytest.raises(ToolError, match="start, end"):
        call(editor, "prepare_audio", options=dict(path="v", start=False, end=1, model="auto"))


def test_prepare_audio_defaults_to_stems_only(editor, monkeypatch):
    separate = Mock(return_value={"stems": {"speech": "voice.wav"}})
    monkeypatch.setattr("clipflow.sound.sound_timeline.separate_audio", separate)
    options = dict(path="original.wav", start=0, end=12)
    media = asyncio.run(editor.call_tool("prepare_audio", {"options": options}))
    assert [part.type for part in media] == ["text"]
    assert json.loads(media[0].text)["stems"] == {"speech": "voice.wav"}
    assert separate.call_args.args[1:] == ("original.wav", 0, 12, "bandit")


def test_compact_owns_handlers_without_another_server(monkeypatch, tmp_path):
    from mcp.server.fastmcp import FastMCP

    instances = []
    init = FastMCP.__init__

    def count(instance, *args, **kwargs):
        instances.append(instance)
        init(instance, *args, **kwargs)

    monkeypatch.setattr(FastMCP, "__init__", count)
    editor = client(tmp_path)

    async def check():
        assert len(await editor.list_tools()) == 4

    asyncio.run(check())
    assert instances == [editor]


def test_private_operation_schemas_match_previous_contract(tmp_path):
    from clipflow.agent.mcp.routes import RoutedActions
    from tests.helpers.operations_server import create_server

    async def check():
        workspace = Workspace(tmp_path)
        reference = {tool.name: tool for tool in await create_server(workspace).list_tools()}
        actions = RoutedActions(workspace)
        for group, routes in ACTIONS.items():
            for name in routes.values():
                current = actions.get(name)
                if name == "visual_catalog":
                    assert name not in reference and group == "edit_visuals"
                    assert current.parameters["properties"] and current.description
                    continue
                assert current.parameters == reference[name].inputSchema
                assert current.description == reference[name].description

    asyncio.run(check())


def test_agent_writes_and_corrects_its_own_effect():
    from clipflow.sdk import check_pixel_code

    guide = check_pixel_code({})
    code = guide["examples"]["red_light"]
    options = dict(code=code, params={"strength": 1.2}, width=128, height=72)
    checked = check_pixel_code(options)
    assert checked["valid"] and checked["passes"] == ["pick", "blur", "add"] and checked["ms_per_frame"] > 0
    with pytest.raises(ValueError, match="Line 3: glow is not available"):
        check_pixel_code(dict(
            code="def p(x, y, src):\n    r, g, b = src(x, y)\n    return glow(r), g, b\ndef effect(src):\n    return p(src)"))
