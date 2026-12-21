"""Protect project reuse, explicit review and bounded picture scheduling."""

import asyncio
import json
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clipflow.application.editing.project import load_project_plan
from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.rendering import interpolation
from clipflow.rendering.project_schedule import render_blocks

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

from clipflow.interfaces.mcp.compact import create_compact_server
from tests.integration.mcp.test_iteration_tools import make_media, make_plan


def test_saved_preflight_and_adjustments(tmp_path):
    make_media(tmp_path)
    plan = make_plan(tmp_path).model_dump(mode="json")
    jobs = EditJobs(Workspace(tmp_path))
    server = create_compact_server(jobs)

    def preflight(**options):
        result = asyncio.run(server.call_tool("export_edit", dict(options=options)))
        return json.loads(result[0].text)

    try:
        baseline = preflight(plan=plan)
        report = preflight(plan=plan, save_plan=True)
        path = report.pop("plan")
        assert report == baseline == preflight(plan=path)
        revision = preflight(plan=path, adjustments=[{"start": 1, "end": 6, "contrast": 1.25}], save_plan=True)
        assert load_project_plan(jobs.workspace, revision["plan"]).adjustments[0].contrast == 1.25
        assert load_project_plan(jobs.workspace, path).adjustments == []
        for args in (dict(adjustments=[{"end": 999}]), dict(save_plan=1), dict(save_plan=True, render=True)):
            with pytest.raises(ToolError):
                preflight(plan=path, **args)
        assert len(list(tmp_path.rglob("preflight-*/project.json"))) == 2
    finally:
        jobs.close()


def test_trial_first_returns_both_views_without_answering():
    jobs = Mock()
    jobs.plan_song.return_value = dict(status="ok", chapters=[dict(music_start=0, duration=2)])
    jobs.try_cut.return_value = dict(status="ok", plan="trial.json", sheets=[b"trial"],
                                     clips=[dict(shot="one", extra=True), dict(shot="two")])
    jobs.check_cut.return_value = dict(status="look", clip=0, sheets=[b"first"])
    server = create_compact_server(jobs)
    args = dict(video="clip.mp4", audio="a.wav", brief="Turn", chapters=[{}], trial_view="first")
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("plan_cut", args))
    jobs.plan_song.assert_not_called()
    result = asyncio.run(server.call_tool("plan_cut", dict(args, trial_chapter=0)))
    assert json.loads(result[0].text)["clips"] == [["one", {"extra": True}], ["two", {}]]
    assert json.loads(result[3].text)["clip"] == 0
    assert [part.type for part in result].count("image") == 2
    jobs.check_cut.assert_called_once_with("trial.json", None)


def test_project_weights_are_scoped_and_reset_even_on_failure(monkeypatch):
    load = Mock(side_effect=lambda name: object())
    monkeypatch.setattr(interpolation, "_load", load)
    with pytest.raises(RuntimeError):
        with interpolation.project_models():
            first = interpolation._model("rife")
            assert first is interpolation._model("rife")
            assert interpolation._model("film") is not first
            raise RuntimeError("abort")
    assert interpolation._model("rife") is not first
    assert load.call_count == 3


def test_blocks_overlap_and_keep_input_order():
    gate = Barrier(2, timeout=5)
    clips = [SimpleNamespace(asset_path="clip", source_start=i, time_map=None, speed=1) for i in range(2)]
    edit = SimpleNamespace(clips=clips)
    blocks = [(0, 0, 12), (12, 1, 12)]

    def build(block):
        gate.wait()
        return block

    assert render_blocks(blocks, edit, build) == blocks
    clips[0].time_map = object()
    assert render_blocks(blocks, edit, build) == blocks
    clips[1].time_map = object()
    seen = []
    render_blocks(blocks, edit, seen.append)
    assert seen == blocks
