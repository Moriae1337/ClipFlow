"""Exercise projected output clocks, version ownership and optional adaptive queues."""

import json

import pytest

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

from clipflow.core.workspace import Workspace
from clipflow.editing.review import edit_map
from tests.integration.mcp.test_codex_workflow import call, client, frames, key, render, respond
from tests.integration.mcp.test_live_events import make_movie


def plan(root, split=1):
    clips = [
        dict(
            asset_path="source.mp4", source_start=a, source_end=b, timeline_start=10 + a, timeline_end=10 + b
        )
        for a, b in [(0, split), (split, 4)]
    ]
    edit = dict(
        music_start=10,
        music_end=14,
        music_path="bed.wav",
        clips=clips,
        dialogue_overlays=[dict(asset_path="line.wav", source_start=0, source_end=1, timeline_start=11.5)],
    )
    path = root / "cut.json"
    path.write_text(json.dumps(edit))
    return path


def test_render_map_keeps_actual_clock_and_samples(tmp_path, monkeypatch):
    make_movie(tmp_path / "cut.mp4")
    snapshot = plan(tmp_path)
    server = client(tmp_path)
    run = key(server)
    with monkeypatch.context() as patch:
        respond(patch, output="cut.mp4", plan=str(snapshot))
        nav = render(server, "explore_motion", "render")["review_workflow"]["edit_map"]
    assert nav["source"] == "plan"
    assert nav["fps"] == 24 and nav["frames"] == 96 and nav["duration_s"] == 4
    assert nav["music_start_s"] == 10 and nav["cut_frames"] == [24]
    assert nav["scheduled_frame_cues"] == [[36, "voice"]]
    snapshot.write_text("{}")
    state = call(server, op="start", run=run, baseline="cut.mp4", passes=["story"])
    assert state["edit_map"] == nav
    call(server, "frames", video="cut.mp4", timestamps=[21 / 24, 27 / 24])
    page = call(server, op="status", run=run, map_offset=0)
    assert "history" not in page and page["edit_map"]["missing_side_within_3f"] == [24]
    call(server, "frames", video="cut.mp4", timestamps=[26 / 24])
    info = call(server, op="status", run=run)["edit_map"]
    assert info["missing_side_within_3f"] == []
    assert info["largest_unsampled_frames"] == [28, 96]
    (tmp_path / "cut.mp4").write_bytes(b"changed")
    assert call(server, op="status", run=run)["edit_map"] == {"source": "stale"}


def test_projection_rejects_incompatible_plan_and_keeps_unknown_boundaries(tmp_path):
    ws = Workspace(tmp_path)
    video = tmp_path / "cut.mp4"
    make_movie(video)
    path = plan(tmp_path)
    assert edit_map.describe(ws, video)["source"] == "unknown"
    for value in ("../not-here.json", "missing.json"):
        assert edit_map.describe(ws, video, {"plan": value})["source"] == "unmatched_plan"
    raw = json.loads(path.read_text())
    project = dict(
        fps=24,
        edit=raw,
        audio={
            "tracks": [
                dict(role="voice", events=[dict(at=0.5)]),
                dict(role="sfx", events=[dict(at=3)]),
                dict(role="music", muted=True, events=[dict(at=0)]),
            ]
        },
    )
    path.write_text(json.dumps(project))
    result = edit_map.describe(
        ws, video, dict(plan=path.name, vfx_layers=[dict(start_frame=20, effects=["bloom"])])
    )
    assert sorted(result["cues"]) == [[12, "voice"], [20, "bloom"], [72, "sfx"]]
    for fps, end in [(30, 14), (24, 15)]:
        project.update(fps=fps)
        raw["music_end"] = end
        path.write_text(json.dumps(project))
        info = edit_map.describe(ws, video, dict(plan=path.name))
        assert info["source"] == "unmatched_plan" and "cuts" not in info


def test_external_map_paging_adaptive_review_and_handoff(tmp_path):
    make_movie(tmp_path / "cut.mp4")
    server = client(tmp_path)
    run = key(server)
    direction = dict(intent="Build suspense", preserve=["Keep the breath"])
    start = dict(run=run, op="start", baseline="cut.mp4", passes=["story", "color"], **direction)
    for invalid in [[0], [96], [10, 10], [14, 5]]:
        with pytest.raises(ToolError, match="cut_frames"):
            call(server, **start, cut_frames=invalid)
    state = call(server, **start, cut_frames=list(range(1, 31)))
    assert state["edit_map"]["next_offset"] == 24 and state["direction"] == direction
    assert call(server, op="status", run=run, map_offset=24)["edit_map"]["cut_frames"] == list(range(25, 31))
    for stage in ("story", "color"):
        call(server, op="advance", run=run, stage=stage, outcome="keep", observation="Opening works")
    frames(server, "cut.mp4")
    verify = dict(
        op="advance", run=run, stage="review", outcome="verified", observation="Color could be warmer"
    )
    with pytest.raises(ToolError, match="next_goal"):
        call(server, **verify, next_passes=["color"])
    with pytest.raises(ToolError, match="distinct"):
        call(server, **verify, next_passes=["color", "color"], next_goal="Warm the shadows")
    state = call(server, **verify, next_goal="Warm the shadows", next_passes=["color"])
    assert state["remaining"] == ["color", "review"] and state["iteration"] == 2
    assert "missing_side_within_3f" not in state["edit_map"]
    call(server, op="pause", run=run)
    server = client(tmp_path)
    new = key(server, turn="new")
    resumed = call(server, op="resume", run=new, previous_run=run)
    assert resumed["direction"] == direction and resumed["edit_map"] == state["edit_map"]
    assert resumed["remaining"] == ["color", "review"]
    call(server, op="advance", run=new, stage="color", outcome="keep", observation="Retain the cool grade")
    frames(server, "cut.mp4")
    done = call(server, **dict(verify, run=new))
    assert done["status"] == "complete"


def test_candidate_map_follows_selection_and_rollback(tmp_path, monkeypatch):
    make_movie(tmp_path / "base.mp4")
    make_movie(tmp_path / "trial.mp4")
    with (tmp_path / "trial.mp4").open("ab") as file:
        file.write(b"\x00\x00\x00\x08free")
    server = client(tmp_path)
    run = key(server)
    call(server, op="start", run=run, baseline="base.mp4", passes=["story"], cut_frames=[40])
    with monkeypatch.context() as patch:
        respond(patch, output="trial.mp4", plan=plan(tmp_path, 2).name)
        active = render(server, "explore_motion", "render")["review_workflow"]
        assert active["baseline"] == "base.mp4" and active["edit_map"]["cut_frames"] == [40]
    accepted = call(
        server,
        op="advance",
        run=run,
        stage="story",
        outcome="rendered",
        render="trial.mp4",
        observation="Hold the reaction",
    )
    assert accepted["edit_map"]["cut_frames"] == [48]
    frames(server, "trial.mp4")
    restored = call(server, op="advance", run=run, stage="review", outcome="restore", observation="Too slow")
    assert restored["edit_map"]["cut_frames"] == [40] and restored["last_frame_indices"] == []


def test_full_project_render_supplies_map_without_a_second_tool(tmp_path):
    import wave

    from clipflow.agent.jobs import EditJobs
    from clipflow.agent.mcp.server import create_server

    make_movie(tmp_path / "source.mp4")
    with wave.open(str(tmp_path / "silence.wav"), "wb") as wav:
        wav.setparams((1, 2, 48000, 0, "NONE", ""))
        wav.writeframes(bytes(2 * 48000 * 4))
    jobs = EditJobs(Workspace(tmp_path))
    try:
        server = create_server(jobs)
        run = key(server)
        edit = dict(
            music_path="silence.wav",
            music_start=0,
            music_end=4,
            clips=[
                dict(asset_path="source.mp4", source_start=a, source_end=b, timeline_start=a, timeline_end=b)
                for a, b in [(0, 1), (1, 2.5), (2.5, 4)]
            ],
        )
        result = render(
            server,
            action="project",
            options=dict(plan=dict(edit=edit, width=320, height=180, fps=24), render=True),
        )
        assert (tmp_path / result["live_version"]).read_bytes() == (tmp_path / result["output"]).read_bytes()
        assert result["review_workflow"]["stage"] == "refine"
        info = result["review_workflow"]["edit_map"]
        assert info["cut_frames"] == [24, 60]
        assert info["plan"] == result["plan"]
        assert info["frames"] == 96 and info["audio_streams"] == 1
        call(server, op="start", run=run, baseline=result["output"], max_iterations=0)
        call(server, "frames", video=result["output"], timestamps=[23 / 24, 1, 2.5])
        sampled = call(server, op="status", run=run)["edit_map"]
        assert sampled["missing_side_within_3f"] == [60]
        done = call(
            server, op="advance", run=run, stage="review", outcome="verified", observation="Test fixture"
        )
        assert done["status"] == "complete"
    finally:
        jobs.close()
