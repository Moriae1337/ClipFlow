"""Exercise tool annotations and warm local inference."""

import asyncio
from unittest.mock import Mock

import numpy as np
import pytest

from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.picture.effects.search import effect_search as vfx_catalog
from clipflow.sound import sound_timeline
from tests.helpers.compact import report

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


def call(server, tool, action, **options):
    return report(server, tool, action=action, options=options)


def test_adaptive_voice_retains_environment_and_handles_unavailable_backup(tmp_path, server, monkeypatch):

    (tmp_path / "voice.wav").touch()
    source = np.full((8820, 2), 0.2, dtype=np.float32)
    silent = np.zeros_like(source)
    monkeypatch.setattr(sound_timeline, "read_audio", lambda *_: source)
    bandit, demucs = Mock(), Mock()
    monkeypatch.setattr("clipflow.sound.bandit.BanditEffectsSeparator", bandit)
    monkeypatch.setattr("clipflow.source.dialogue.demucs.DemucsDialogueSeparator", demucs)
    args = dict(path="voice.wav", start=0, end=0.2, model="adaptive")

    def separate():
        return call(server, "prepare_audio", "separate", **args)

    bandit.return_value.stems.return_value = dict(speech=source, effects=silent)
    assert separate()["selected_stem"] == "speech"
    demucs.assert_not_called()
    assert separate()["selected_stem"] == "speech"
    bandit.return_value.stems.assert_called_once()
    source[0] = 0.3
    bandit.return_value.stems.return_value = dict(speech=silent, effects=source)
    demucs.return_value.vocals.return_value = source
    result = separate()
    assert result["selected_stem"] == "demucs_vocals" and result["environment_available"]
    assert set(result["stems"]) == {"speech", "effects", "demucs_vocals", "original"}
    demucs.return_value.vocals.side_effect = RuntimeError("offline")
    source[0] = 0.4
    fallback = separate()
    assert fallback["selected_stem"] == "speech" and fallback["failures"]["demucs"] == "offline"


def test_local_editing_tool_annotations_and_source_actions(tmp_path):
    server = create_server(Workspace(tmp_path))
    listed = asyncio.run(server.list_tools())
    tools = {tool.name: tool for tool in listed}
    actions = tools["prepare_audio"].inputSchema["properties"]["action"]
    assert actions["default"] == "separate" and {"lines", "search"} <= set(actions["enum"])
    for name in ("prepare_audio", "review_edit", "edit_visuals"):
        hints = tools[name].annotations
        assert hints.readOnlyHint is False, name
        assert hints.destructiveHint is False and hints.openWorldHint is False, name


def test_only_tools_without_network_or_destructive_actions_are_labelled_local(tmp_path):
    from clipflow.agent.mcp.routes import ACTIONS, RoutedActions

    workspace = Workspace(tmp_path)
    operations = RoutedActions(workspace)
    tools = {tool.name: tool.annotations for tool in asyncio.run(create_server(workspace).list_tools())}
    # These reach the network only with arguments that local tools refuse.
    guarded = {"compare_enhancement", "enhance_video"}
    assert tools["search_online"].openWorldHint and "design_graphics" not in tools
    for group, actions in ACTIONS.items():
        found = {name: operations.get(name).annotations for name in actions.values()}
        hints = [hint for name, hint in found.items() if name not in guarded]
        local = all(hint and hint.openWorldHint is False and hint.destructiveHint is False for hint in hints)
        labelled = bool(tools[group] and tools[group].openWorldHint is False)
        assert local or not labelled, group
    assert not operations.pending


def test_local_tools_refuse_network_arguments(tmp_path, monkeypatch):
    from clipflow.agent.mcp.routes import RoutedActions

    reached = []

    async def invoke(self, name, arguments):
        reached.append(name)
        return {}

    monkeypatch.setattr(RoutedActions, "invoke", invoke)
    monkeypatch.setattr("clipflow.setup.api_keys.refresh", dict)
    server = create_server(Workspace(tmp_path))
    for tool, action, options in (
        ("edit_visuals", "compare_enhancement", dict(video="v.mp4", download=True)),
        ("edit_visuals", "enhance", dict(video="v.mp4", enhancement=dict(model="general", download=True))),
    ):
        with pytest.raises(ToolError, match="search_online"):
            call(server, tool, action, **options)
    assert not reached
    for action in ("overlays", "overlay", "import", "save_graphics", "overlay_source"):
        with pytest.raises(ToolError, match="Unknown edit_visuals action"):
            call(server, "edit_visuals", action)
    for name in ("provider", "openverse", "search_provider", "inspect_provider", "import_provider"):
        with pytest.raises(ToolError, match="Unknown|Input should"):
            call(server, "prepare_audio", name)
    asyncio.run(server.call_tool("search_online", dict(
        action="compare_enhancement", options=dict(video="v.mp4", download=True))))
    assert reached == ["compare_enhancement"]


def test_model_fallback_reuses_success_and_honors_explicit_selection(server, tmp_path, monkeypatch):

    (tmp_path / "excerpt.wav").touch()
    audio = np.zeros((4410, 2), dtype=np.float32)
    monkeypatch.setattr(sound_timeline, "read_audio", lambda *_: audio)
    missing = Mock(side_effect=RuntimeError("missing weights"))
    fallback = Mock()
    fallback.return_value.vocals.return_value = audio
    monkeypatch.setattr("clipflow.sound.bandit.BanditEffectsSeparator", missing)
    monkeypatch.setattr("clipflow.source.dialogue.demucs.DemucsDialogueSeparator", fallback)
    args = dict(path="excerpt.wav", start=0, end=0.1)
    for _ in range(2):
        report = call(server, "prepare_audio", "separate", model="auto", **args)
        assert report["selected_model"] == "demucs" and not report["environment_available"]
        assert report["failures"] == {"bandit": "missing weights"}
    fallback.assert_called_once()
    with pytest.raises(ToolError, match="missing weights"):
        call(server, "prepare_audio", "separate", model="bandit", **args)
    fallback.return_value.vocals.side_effect = RuntimeError("second failure")
    with pytest.raises(ToolError, match="second failure"):
        call(server, "prepare_audio", "separate", model="auto", **args)


def test_vector_snapshot_invalidates_changed_documents(tmp_path, monkeypatch):
    from clipflow.source.catalog import encoder

    ws = Workspace(tmp_path)
    path = tmp_path / "vectors"
    monkeypatch.setattr(ws, "cache_path", lambda *_: path)
    engine = Mock(identity={"model": "fixture"}, dimension=2)
    engine.encode.side_effect = lambda docs: np.ones((len(docs), 2), dtype=np.float32)
    monkeypatch.setattr(encoder, "LocalTextEncoder", lambda: engine)
    monkeypatch.setattr(vfx_catalog, "_EMBEDDINGS", vfx_catalog.OrderedDict())
    cards = [vfx_catalog.Card(str(i), "image", "asset", f"glow {i}") for i in range(40)]
    rank = vfx_catalog.workspace_rank
    rank(ws, cards, "glow", fast=True)
    engine.encode.assert_not_called()
    first = rank(ws, cards, "glow")
    assert path.is_file() and engine.encode.call_count == 2
    vfx_catalog._EMBEDDINGS.clear()
    assert rank(ws, cards, "glow") == first
    assert engine.encode.call_count == 3
    vfx_catalog._EMBEDDINGS.clear()
    rank(ws, cards[:-1], "glow")
    assert engine.encode.call_count == 5
    path.write_bytes(b"broken")
    vfx_catalog._EMBEDDINGS.clear()
    rank(ws, cards[:-1], "glow")
    assert engine.encode.call_count == 7


def test_bandit_uses_the_configured_store_even_when_local_weights_exist(tmp_path, monkeypatch):
    from clipflow.sound import bandit

    monkeypatch.delenv("CLIPFLOW_BANDIT_DIR", raising=False)
    monkeypatch.delenv("CLIPFLOW_MODELS_DIR", raising=False)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    local = tmp_path / ".clipflow-models/bandit"
    local.mkdir(parents=True)
    (local / bandit.WEIGHTS).touch()
    assert bandit.BanditEffectsSeparator().weights.parent == tmp_path / "data/models/bandit"
    custom = tmp_path / "custom"
    monkeypatch.setenv("CLIPFLOW_BANDIT_DIR", str(custom))
    assert bandit.BanditEffectsSeparator().weights.parent == custom
