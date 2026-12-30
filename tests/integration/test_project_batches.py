"""Protect project reuse, explicit review and bounded picture scheduling."""

import hashlib
import json
from functools import partial
from threading import Barrier, Event, Lock, get_ident
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clipflow.agent.project import deliver, fill_project, render_project
from clipflow.core.contracts.project import ProjectPlan
from clipflow.core.hardware import available_memory
from clipflow.core.plans import load_project_plan
from clipflow.core.workspace import Workspace
from clipflow.editing.project import project_render
from clipflow.editing.project.project_render import render_blocks
from clipflow.picture.rendering.enhance import interpolation
from tests.helpers.evidence import make_media, make_plan


@pytest.fixture
def project(tmp_path):
    make_media(tmp_path)
    plan = make_plan(tmp_path).model_dump(mode="json")
    workspace = Workspace(tmp_path)
    return plan, workspace, partial(render_project, workspace)


def test_project_range_follows_the_requested_rate(project):
    _, _, export = project
    for start, end in ((True, 2), (0, 1.5), (3, 3), (-1, 1), (4, 2)):
        with pytest.raises(ValueError, match="whole frames"):
            export(plan="project.json", start=start, end=end, user_fps=48)
    report = export(plan="project.json", start=6, end=12, user_fps=48)
    assert (report["start"], report["end"], report["total"]) == (12, 24, 72)


def test_delivery_copies_mp4_without_overwriting_or_escaping(tmp_path, monkeypatch):
    workspace = Workspace(tmp_path)
    av = pytest.importorskip("av")
    source = tmp_path / "output/mcp/test/composition.mp4"
    source.parent.mkdir(parents=True)
    with av.open(str(source), "w") as media:
        track = media.add_stream("libx264", rate=24)
        track.width, track.height = 64, 48
        media.mux(track.encode(av.VideoFrame(64, 48, "yuv420p")))
        media.mux(track.encode())
    options = {"video": str(source), "filename": "final.mp4"}
    result = deliver(workspace, **options)
    assert result["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["output"] == "output/final/final.mp4"
    assert (tmp_path / result["output"]).read_bytes() == source.read_bytes()
    assert result["bytes"] == source.stat().st_size
    assert result["video"] == dict(codec="h264", size=[64, 48], fps=24.0, frames=1)
    beside = dict(options, filename="V1.mp4", folder=".", clean=True)
    placed = deliver(workspace, **beside)
    assert placed["output"] == "V1.mp4" and (tmp_path / "V1.mp4").is_file()
    assert placed["cleaned"] == dict(removed=0, freed_mb=0.0) and source.is_file()
    cleanup = Mock(side_effect=OSError("busy"))
    monkeypatch.setattr("clipflow.live.edits.project_files.remove_old_previews", cleanup)
    with pytest.raises(FileExistsError):
        deliver(workspace, **options, clean=True)
    cleanup.assert_not_called()
    final = deliver(workspace, str(source), "another.mp4", clean=True)
    assert final["cleaned"] == {"error": "busy"} and (tmp_path / final["output"]).is_file()
    cleanup.assert_called_once_with(workspace.root, keep=str(source))
    for name in ("../bad.mp4", "NUL.mp4", "C:bad.mp4", "bad.mp4:data"):
        with pytest.raises(ValueError):
            deliver(workspace, str(source), name)
    with pytest.raises(ValueError, match="output/final"):
        deliver(workspace, str(source), "bad.mp4", folder="../")
    with pytest.raises(ValueError):
        deliver(workspace, result["output"], "new.mp4")


def test_clip_revision_revalidates_source_duration_and_preserves_original(tmp_path):
    plan = {"edit": {
        "music_path": "song.wav", "music_start": 0, "music_end": 2,
        "clips": [{"asset_path": "scene.mp4", "source_start": 0, "source_end": 2,
                   "timeline_start": 0, "timeline_end": 2}],
    }}
    path = tmp_path / "project.json"
    path.write_text(json.dumps(plan))
    ws = Workspace(tmp_path)
    update = {"index": 0, "speed": 0.5, "source_end": 1}
    revised, _ = fill_project(ws, path.name, clip_updates=[update])
    clip = revised.edit.clips[0]
    assert (clip.speed, clip.source_end, clip.timeline_end) == (0.5, 1, 2)
    for bad in ([], [update, update], [dict(update, index=-1)], [dict(update, index=True)],
                [dict(update, timeline_end=1)], [{"index": 0, "speed": 0.5}]):
        with pytest.raises(ValueError):
            fill_project(ws, path.name, clip_updates=bad)
    assert json.loads(path.read_text()) == plan


def test_project_renders_only_the_requested_clip_revision(tmp_path):
    make_media(tmp_path)
    original = make_plan(tmp_path)
    update = dict(index=0, speed=0.5, source_end=0.25)
    result = render_project(Workspace(tmp_path), "project.json", clip_updates=[update], start=0, end=12, render=True)
    saved = json.loads((tmp_path / result["output"]).with_name("report.json").read_bytes())
    for field in ("blocks", "mix", "qa"):
        assert result[field] == saved[field]
    assert result["qa"]["frames"] == 12 and result["qa"]["clock_ok"]
    assert ProjectPlan.model_validate_json((tmp_path / "project.json").read_bytes()) == original


def test_saved_preflight_and_adjustments(tmp_path, project):
    plan, workspace, export = project
    baseline = export(plan=plan)
    report = export(plan=plan, save_plan=True)
    path = report.pop("plan")
    assert report == baseline == export(plan=path)
    revision = export(plan=path, adjustments=[{"start": 1, "end": 6, "contrast": 1.25}], save_plan=True)
    assert load_project_plan(workspace, revision["plan"]).adjustments[0].contrast == 1.25
    assert load_project_plan(workspace, path).adjustments == []
    for args in (dict(adjustments=[{"end": 999}]), dict(save_plan=1), dict(save_plan=True)):
        with pytest.raises(ValueError):
            export(plan=path, **args)
    assert len(list(tmp_path.rglob("preflight-*/project.json"))) == 2
    rendered = export(plan=plan, save_plan=True, render=True)
    assert (tmp_path / rendered["output"]).is_file() and export(plan=rendered["plan"]) == baseline


def test_an_old_plan_renders_in_the_size_picked_in_the_player(tmp_path, project):
    from clipflow.live.edits import edit_format
    from clipflow.live.edits.versions import publish
    from clipflow.picture.rendering.stream_info import probe_stream

    def rendered(report):
        stream = probe_stream(tmp_path / report["output"])
        return stream["width"], stream["height"]

    plan, workspace, export = project
    saved = export(plan=plan, save_plan=True)["plan"]
    first = export(plan=saved, render=True)
    old = plan["width"], plan["height"]
    assert rendered(first) == old and "format_choice" not in first
    publish(tmp_path / first["output"], tmp_path / "output/live", why="The first version for this test.")
    double = old[0] * 2, old[1] * 2
    edit_format.choose(tmp_path / "output/live", double, old)
    second = export(plan=saved, render=True)
    assert rendered(second) == double and second["format_choice"]["width"] == double[0]
    assert load_project_plan(workspace, second["plan"]).width == double[0]
    # The chat came later than the player, so its size replaces the pick.
    assert rendered(export(plan=saved, render=True, user_size=list(old))) == old
    assert edit_format.chosen(tmp_path / "output/live") == old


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
    monkeypatch.setattr(project_render, "available_memory", lambda: 64_000_000_000)
    monkeypatch.setattr(project_render.os, "cpu_count", lambda: 16)


def test_low_memory_and_small_cpus_render_fewer_shots(monkeypatch):
    for free, cpus, expected in [(None, 16, 3), (8e9, 16, 3), (2.7e9, 16, 2), (0.5e9, 16, 1), (8e9, 4, 2)]:
        monkeypatch.setattr(project_render, "available_memory", Mock(return_value=free and int(free)))
        monkeypatch.setattr(project_render.os, "cpu_count", Mock(return_value=cpus))
        assert project_render.shot_limit(3) == expected
    memory = available_memory()
    assert memory is None or memory > 0


def shot(source, **extra):
    return SimpleNamespace(asset_path="clip", source_start=source, time_map=None, speed=1, **extra)


def test_blocks_overlap_and_keep_input_order(roomy):
    gate = Barrier(2, timeout=5)
    clips = [shot(i) for i in range(2)]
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
    clips = [shot(i) for i in range(4)]
    failed = Event()

    def build(block):
        if block[1] == 0:
            assert failed.wait(5)
            raise ValueError("first")
        failed.set()
        raise RuntimeError("later")

    with pytest.raises(ValueError, match="first"):
        render_blocks([(i, i, 1) for i in range(4)], SimpleNamespace(clips=clips), build)
