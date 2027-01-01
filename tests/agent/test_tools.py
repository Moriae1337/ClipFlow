import asyncio
from unittest.mock import Mock

import numpy as np
import pytest
from mcp.server.fastmcp.exceptions import ToolError
from PIL import Image

from clipflow.agent.client import editing_session
from clipflow.agent.mcp.routes import ACTIONS
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.sound.separation import separate as separation
from tests.helpers.compact import report


def test_server_exposes_only_current_tools(editor):
    tools = {tool.name: tool for tool in asyncio.run(editor.list_tools())}
    assert set(tools) == {"prepare_audio", "edit_visuals", "review_edit", "search_online"}
    fields = tools["review_edit"].inputSchema["properties"]
    assert set(fields) == {"action", "options"}
    assert fields["action"]["const"] == "workflow"
    # Annotations are client approval hints. Only the rest counts against the agent's context.
    schemas = (tool.model_dump_json(exclude_none=True, exclude={"annotations"}) for tool in tools.values())
    assert sum(map(len, schemas)) < 5000


def test_mcp_actions():
    assert {group: set(actions) for group, actions in ACTIONS.items()} == {
        "edit_visuals": {"catalog", "segment", "sequence", "prepare_video", "enhance", "compare_enhancement"},
        "prepare_audio": {"search", "lines", "separate", "narrate"},
        "search_online": {"search", "inspect_provider", "import_provider", "compare_enhancement", "narrate",
                          "elevenlabs_voices", "fish_status"},
    }


def test_catalog_through_stdio(tmp_path):
    (tmp_path / ".clipflow-library/overlays").mkdir(parents=True)
    Image.new("RGB", (32, 24), "red").save(tmp_path / ".clipflow-library/overlays/blur.png")

    async def run():
        async with editing_session(tmp_path, timeout=90) as session:
            reply = await session.call_tool("edit_visuals", {
                "action": "catalog", "options": dict(intent="blur", limit=1, fast=True),
            })
            assert not reply.isError and any(part.type == "image" for part in reply.content)
            assert (await session.call_tool("export_edit", {})).isError

    asyncio.run(run())


def test_installed_app_starts_the_server_program_beside_it(tmp_path, monkeypatch):
    started = []

    def connect(server, errlog):
        started.append(server)
        raise ConnectionError

    monkeypatch.setattr("mcp.client.stdio.stdio_client", connect)
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setattr("sys.executable", str(tmp_path / "clipflow.exe"))

    async def run():
        async with editing_session(tmp_path):
            pass

    with pytest.raises(ConnectionError):
        asyncio.run(run())
    assert started[0].command == str(tmp_path / "clipflow-mcp.exe")
    assert started[0].args == ["--workspace", str(tmp_path)]


def dispatch(server, tool, action, **options):
    return report(server, tool, action=action, options=options)


def test_only_the_online_tool_is_labelled_as_reaching_the_network(tmp_path):
    from clipflow.agent.mcp.routes import ACTIONS

    tools = {tool.name: tool.annotations for tool in asyncio.run(create_server(Workspace(tmp_path)).list_tools())}
    assert {name for name, hints in tools.items() if hints.openWorldHint} == {"search_online"}
    online = {"search_media", "inspect_provider", "import_provider", "elevenlabs_voices", "fish_status"}
    assert {handler.__name__ for handler in ACTIONS["search_online"].values()} >= online
    for group, actions in ACTIONS.items():
        assert group == "search_online" or online.isdisjoint(handler.__name__ for handler in actions.values())


def test_local_tools_refuse_network_arguments(tmp_path, monkeypatch):
    from clipflow.picture.rendering.enhance import enhancement

    (tmp_path / "v.mp4").touch()
    compare = Mock(return_value={})
    enhance = Mock(return_value={})
    monkeypatch.setattr(enhancement, "compare_enhancement", compare)
    monkeypatch.setattr(enhancement, "enhance_video", enhance)
    monkeypatch.setattr("clipflow.setup.api_keys.refresh", dict)
    server = create_server(Workspace(tmp_path))
    for tool, action, options in (
        ("edit_visuals", "compare_enhancement", dict(video="v.mp4", download=True)),
        ("edit_visuals", "enhance", dict(video="v.mp4", enhancement=dict(model="general", download=True))),
    ):
        with pytest.raises(ToolError, match="search_online"):
            dispatch(server, tool, action, **options)
    compare.assert_not_called()
    enhance.assert_not_called()
    for action in ("overlays", "overlay", "import", "save_graphics", "overlay_source"):
        with pytest.raises(ToolError, match="Unknown edit_visuals action"):
            dispatch(server, "edit_visuals", action)
    for name in ("provider", "openverse", "search_provider", "inspect_provider", "import_provider"):
        with pytest.raises(ToolError, match="Unknown|Input should"):
            dispatch(server, "prepare_audio", name)
    asyncio.run(server.call_tool("search_online", dict(
        action="compare_enhancement", options=dict(video="v.mp4", download=True))))
    compare.assert_called_once()
    assert compare.call_args.kwargs["download"] is True


def test_model_fallback_reuses_success_and_honors_explicit_selection(editor, tmp_path, monkeypatch):
    (tmp_path / "excerpt.wav").touch()
    audio = np.zeros((4410, 2), dtype=np.float32)
    monkeypatch.setattr(separation, "decode_excerpt", lambda *_: audio)
    missing = Mock(side_effect=RuntimeError("missing weights"))
    fallback = Mock()
    fallback.return_value.vocals.return_value = audio
    monkeypatch.setattr("clipflow.sound.separation.bandit.BanditEffectsSeparator", missing)
    monkeypatch.setattr("clipflow.sound.separation.demucs.DemucsDialogueSeparator", fallback)
    args = dict(path="excerpt.wav", start=0, end=0.1)
    for _ in range(2):
        report = dispatch(editor, "prepare_audio", "separate", model="auto", **args)
        assert report["selected_model"] == "demucs" and not report["environment_available"]
        assert report["failures"] == {"bandit": "missing weights"}
    fallback.assert_called_once()
    with pytest.raises(ToolError, match="missing weights"):
        dispatch(editor, "prepare_audio", "separate", model="bandit", **args)
    fallback.return_value.vocals.side_effect = RuntimeError("second failure")
    with pytest.raises(ToolError, match="second failure"):
        dispatch(editor, "prepare_audio", "separate", model="auto", **args)


def request(server, name, **arguments):
    return asyncio.run(server.call_tool(name, arguments))


def test_invalid_action_options_name_missing_and_unknown_fields():
    server = create_server(Mock())
    with pytest.raises(ToolError) as error:
        request(server, "edit_visuals", action="segment", options={"invalid_option": 1})
    assert "video" in str(error.value) and "invalid_option" in str(error.value)


@pytest.fixture
def tracked(tmp_path, monkeypatch):
    """Save a real mask of a moving box without loading SAM."""
    import subprocess
    from contextlib import nullcontext

    import numpy as np

    from clipflow.picture.segmentation import layer_masks

    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=24", "-frames:v", "12",
                    str(tmp_path / "shot.mp4")], check=True)

    def track(folder, seed, *, start_frame):
        for index in range(8):
            mask = np.zeros_like(seed)
            mask[300:800, 100 * index:100 * index + 400] = 255
            x = 100 * index + 100
            mask[400:404, x:x + 4] = 0
            mask[500:520, x:x + 20] = 0
            yield index, mask

    predictors = Mock()
    predictors.image.segment.return_value = np.full((1080, 1920), 255, np.uint8)
    predictors.tracker.return_value.track = track
    monkeypatch.setattr(layer_masks, "_session", lambda model: nullcontext(predictors))
    return dict(video="shot.mp4", start_frame=2, duration_frames=8, seed_frame=2, box=[200, 300, 600, 800], mask_id="box")


def test_named_mask_survives_duplicate_and_remains_readable(editor, tracked, tmp_path):
    from clipflow.picture.segmentation import layer_masks

    saved = report(editor, "edit_visuals", action="segment", options=tracked)
    with pytest.raises(ToolError, match="box"):
        report(editor, "edit_visuals", action="segment", options=dict(tracked, seed_frame=3))
    import clipflow as cf

    ws = cf.open_workspace(tmp_path)
    record, = layer_masks.registry(ws).snapshot().masks
    assert record.id == saved["mask_id"] == "box"
    assert record.track.model_dump(mode="json") == saved["track"]
    assert record.recipe == saved["recipe"]
    later, first = cf.mask_frames(ws, saved["mask_id"], frames=[7, 2])
    assert first.shape == later.shape == (1080, 1920)
    assert first[600, 200] > later[600, 200] and first[600, 700] < later[600, 700]


def test_unknown_action_and_invalid_arguments(editor):
    with pytest.raises(ToolError, match="Choose publish"):
        report(editor, "review_edit", action="workflow", options={"op": "unknown"})
    with pytest.raises(ToolError, match="Unknown"):
        report(editor, "edit_visuals", action="render", options={})
    with pytest.raises(ToolError, match="unknown.*version"):
        report(editor, "edit_visuals", action="sequence", options={"mask_id": "box", "version": 1})
    with pytest.raises(ToolError, match="missing"):
        report(editor, "prepare_audio", action="search", options={})
    with pytest.raises(ToolError, match="start and end"):
        report(editor, "prepare_audio", options=dict(path="v", end=1, model="auto"))
    with pytest.raises(ToolError, match="either start and end or ranges"):
        report(editor, "prepare_audio", options=dict(path="v", start=0, end=1, ranges=[[0, 1]]))


def test_full_report_checks_output_and_every_model(monkeypatch, tmp_path):
    from clipflow.agent import capabilities
    from clipflow.core.workspace import Workspace
    from clipflow.setup import models

    ws, calls = Workspace(tmp_path), []
    monkeypatch.setattr(models, "model_report", lambda name, *, workspace=None: calls.append((name, workspace)) or {})
    monkeypatch.setattr(capabilities, "_cuda", lambda name: {"device_count": 0})
    monkeypatch.setattr(capabilities, "_model_status", lambda ws: {})
    result = capabilities.health_report(ws)
    assert [name for name, _ in calls] == ["whisper", "semantic", "clap", "sam", "bandit", "demucs", "rife", "film"]
    assert all(workspace is ws for _, workspace in calls)
    assert result["writable"] and {"blender", "hyperframes"} <= result["features"].keys()
