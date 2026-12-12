import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from tests.integration.rendering import test_mapped_renderer

from clipflow.application.editing.time_map_render import render_time_map
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.plan import EditPlan, TimelineClip
from clipflow.contracts.time_map import TimeKeyframe, TimeMap

media = test_mapped_renderer.media


def plan(video="input.mkv", music="music.wav", mode="off"):
    clip = TimelineClip(
        asset_path=video,
        source_start=0,
        source_end=1,
        timeline_start=0,
        timeline_end=2,
        interpolation=mode,
        time_map=TimeMap((TimeKeyframe(0, 0), TimeKeyframe(2, 1))),
    )
    return EditPlan(music_path=music, music_end=2, clips=[clip])


def test_default_omitted_and_mapped_options_round_trip():
    assert "interpolation" not in plan().model_dump_json()
    for mode in ("auto", "rife", "film"):
        original = plan(mode=mode)
        assert EditPlan.model_validate_json(original.model_dump_json()) == original
    with pytest.raises(ValidationError, match="requires a time_map"):
        TimelineClip.model_validate(dict(plan(mode="rife").clips[0].model_dump(), time_map=None))


def test_workspace_rejects_external_source(tmp_path):
    with pytest.raises(ValueError, match="inside"):
        render_time_map(Workspace(tmp_path), plan("../input.mkv"), 160, 90, 20)


def test_sdk_render_report_and_replayable_snapshot(media, monkeypatch):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.tools import create_server
    from clipflow.rendering import interpolation

    workspace = Workspace(Path(media[0]).parent)
    server = create_server(SimpleNamespace(workspace=workspace))
    monkeypatch.setattr(interpolation, "_load", lambda name: SimpleNamespace(interpolate=lambda a, b, t: b))

    async def run():
        request = dict(plan=plan(mode="rife").model_dump(mode="json"), width=160, height=90, fps=20)
        result = await server.call_tool("render_time_map", request)
        report = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
        assert (workspace.root / report["output"]).stat().st_size > 0
        assert EditPlan.model_validate_json((workspace.root / report["plan"]).read_text()) == plan(
            mode="rife"
        )
        assert report["frame_count"] == 40
        assert report["mapped_decisions"]["rife"] == 19
        assert report["mapped_decisions"]["boundary"] == 1

    anyio.run(run)
