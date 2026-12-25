"""Protect project reuse, explicit review and bounded picture scheduling."""

import asyncio
import json
from threading import Barrier, Event, Lock, get_ident
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clipflow.agent.jobs import EditJobs
from clipflow.core.hardware import available_memory
from clipflow.core.workspace import Workspace
from clipflow.editing.project import schedule as project_schedule
from clipflow.editing.project.project_render import load_project_plan
from clipflow.editing.project.schedule import render_blocks
from clipflow.picture.rendering.enhance import interpolation

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

from clipflow.agent.mcp.server import create_server
from tests.integration.mcp.test_iteration_tools import make_media, make_plan


def test_saved_preflight_and_adjustments(tmp_path):
    make_media(tmp_path)
    plan = make_plan(tmp_path).model_dump(mode="json")
    jobs = EditJobs(Workspace(tmp_path))
    server = create_server(jobs)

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


def test_an_old_plan_renders_in_the_size_picked_in_the_player(tmp_path):
    from clipflow.live import edit_format
    from clipflow.live.versions import publish
    from clipflow.picture.rendering.animation_video import probe_stream

    make_media(tmp_path)
    plan = make_plan(tmp_path).model_dump(mode="json")
    jobs = EditJobs(Workspace(tmp_path))
    server = create_server(jobs)

    def export(**options):
        result = asyncio.run(server.call_tool("export_edit", dict(options=options)))
        return json.loads(result[0].text)

    def rendered(report):
        stream = probe_stream(tmp_path / report["output"])
        return stream["width"], stream["height"]

    try:
        saved = export(plan=plan, save_plan=True)["plan"]
        first = export(plan=saved, render=True)
        old = plan["width"], plan["height"]
        assert rendered(first) == old and "format_choice" not in first
        publish(tmp_path / first["output"], tmp_path / "output/live", why="The first version for this test.")
        double = old[0] * 2, old[1] * 2
        edit_format.choose(tmp_path / "output/live", double, old)
        second = export(plan=saved, render=True)
        assert rendered(second) == double and second["format_choice"]["width"] == double[0]
        assert load_project_plan(jobs.workspace, second["plan"]).width == double[0]
        # The chat came later than the player, so its size replaces the pick.
        assert rendered(export(plan=saved, render=True, user_size=list(old))) == old
        assert edit_format.chosen(tmp_path / "output/live") == old
    finally:
        jobs.close()


def test_trial_first_returns_both_views_without_answering():
    jobs = Mock()
    jobs.plan_song.return_value = dict(status="ok", chapters=[dict(music_start=0, duration=2)])
    jobs.try_cut.return_value = dict(status="ok", plan="trial.json", sheets=[b"trial"],
                                     clips=[dict(shot="one", extra=True), dict(shot="two")])
    jobs.check_cut.return_value = dict(status="look", clip=0, sheets=[b"first"])
    server = create_server(jobs)
    args = dict(video="clip.mp4", audio="a.wav", brief="Turn", chapters=[dict(music_start=0, duration=2, source=[0, 9])], trial_view="first")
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


@pytest.fixture
def roomy(monkeypatch):
    monkeypatch.setattr(project_schedule, "available_memory", lambda: 64_000_000_000)
    monkeypatch.setattr(project_schedule.os, "cpu_count", lambda: 16)


def test_low_memory_and_small_cpus_render_fewer_shots(monkeypatch):
    for free, cpus, expected in [(None, 16, 3), (8e9, 16, 3), (2.7e9, 16, 2), (0.5e9, 16, 1), (8e9, 4, 2)]:
        monkeypatch.setattr(project_schedule, "available_memory", Mock(return_value=free and int(free)))
        monkeypatch.setattr(project_schedule.os, "cpu_count", Mock(return_value=cpus))
        assert project_schedule.shot_limit(3) == expected
    assert available_memory() is None or available_memory() > 0


def test_blocks_overlap_and_keep_input_order(roomy):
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


def test_effect_blocks_overlap_but_retimed_blocks_and_repeated_cuts_do_not(roomy):
    gate = Barrier(3, timeout=5)

    def shot(source, **extra):
        return SimpleNamespace(**dict(asset_path="clip", source_start=source, time_map=None, speed=1), **extra)

    clips = [shot(i, effect_stack=object()) for i in range(3)]
    blocks = [(i, i, 1) for i in range(3)]

    def meet(block):
        gate.wait()
        return block

    assert render_blocks(blocks, SimpleNamespace(clips=clips), meet) == blocks

    clips = [shot(0), shot(1), shot(0), shot(3)]
    for clip in (clips[1], clips[3]):
        clip.time_map = object()
    active, clashes, threads = [], [], set()
    lock = Lock()

    def build(block):
        clip = clips[block[1]]
        group = "retimed" if clip.time_map else clip.source_start
        if clip.time_map:
            threads.add(get_ident())
        with lock:
            clashes.extend([group] if group in active else [])
            active.append(group)
        sleep(0.02)
        with lock:
            active.remove(group)
        return block

    blocks = [(i, i, 1) for i in range(4)]
    assert render_blocks(blocks, SimpleNamespace(clips=clips), build) == blocks
    assert not clashes and threads == {get_ident()}


def test_blocks_report_the_earliest_failure(roomy):
    clips = [SimpleNamespace(asset_path="clip", source_start=i, time_map=None, speed=1) for i in range(4)]
    failed = Event()

    def build(block):
        if block[1] == 0:
            assert failed.wait(5)
            raise ValueError("first")
        failed.set()
        raise RuntimeError("later")

    with pytest.raises(ValueError, match="first"):
        render_blocks([(i, i, 1) for i in range(4)], SimpleNamespace(clips=clips), build)
