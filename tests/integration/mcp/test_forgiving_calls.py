"""Calls agents repeatedly got wrong in recorded edits now reach the operation they meant."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np
import pytest

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

from clipflow.agent.jobs import EditJobs
from clipflow.agent.mcp.routes import RoutedActions
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace


def call(server, name, **args):
    reply = asyncio.run(server.call_tool(name, args))
    return reply[0] if isinstance(reply, tuple) else reply


def write_video(path: Path, frames: int = 48) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (320, 180))
    for i in range(frames):
        frame = np.full((180, 320, 3), (i * 5 % 256, 90, 40 if i < frames // 2 else 220), np.uint8)
        cv2.rectangle(frame, (i * 5, 40), (i * 5 + 40, 120), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def planner():
    jobs = Mock()
    jobs.plan_song.return_value = dict(status="ok", chapters=[dict(music_start=0, duration=8)])
    jobs.try_cut.return_value = {"status": "ok", "sheets": []}
    return jobs, dict(video="v.mp4", audio="s.mp3", brief="b")


def test_timing_of_a_single_chapter_needs_no_index():
    jobs, base = planner()
    call(create_server(jobs), "plan_cut", **base, chapters=[dict(music_start=0, duration=8, source=[0, 9])], timing={"auto_shift": True})
    assert jobs.try_cut.call_args.kwargs["auto_shift"] is True
    with pytest.raises(ToolError, match="require trial_chapter"):
        call(create_server(jobs), "plan_cut", **base, chapters=[dict(music_start=0, duration=8, source=[0, 9])] * 2, timing={})


def test_chapter_accepts_source_start_and_end():
    jobs, base = planner()
    call(create_server(jobs), "plan_cut", **base, chapters=[
        dict(music_start=0, duration=8, source_start=5, source_end=90, story="x")])
    assert jobs.plan_song.call_args.args[3] == [dict(music_start=0, duration=8, story="x", source=[5, 90])]


def test_measure_reads_several_windows_with_one_reference(monkeypatch):
    seen = AsyncMock(side_effect=lambda group, action, options: options)
    monkeypatch.setattr(RoutedActions, "call", seen)
    server = create_server(Mock())
    reply = call(server, "review_edit", action="measure",
                 options={"path": "a.mp4", "reference": "m.wav", "ranges": [[0, 20], [20, 40]]})
    windows = json.loads(reply[0].text)["windows"]
    assert [(w["start"], w["end"], w["reference"]) for w in windows] == [(0, 20, "m.wav"), (20, 40, "m.wav")]
    with pytest.raises(ToolError, match="one to three"):
        call(server, "review_edit", action="measure", options={"path": "a.mp4", "ranges": [[0, 1]] * 4})


def test_errors_name_tools_the_agent_has(monkeypatch):
    server = create_server(SimpleNamespace(
        workspace=None, cut_audio_plan=Mock(side_effect=ValueError("call apply_cut until state is done"))))
    with pytest.raises(ToolError, match="call preview_edit until"):
        call(server, "mix_audio", action="from_cut", options={"plan": "cut.json"})


def test_unknown_recipe_lists_close_ids():
    from clipflow.picture.effects.effect_recipes import visual_recipe

    with pytest.raises(ValueError, match="recipe:impact"):
        visual_recipe("impact", 8)


def test_source_length_comes_from_a_real_file(tmp_path):
    (tmp_path / "input").mkdir()
    write_video(tmp_path / "input" / "v.mp4")
    assert EditJobs(Workspace(tmp_path)).source_seconds("input/v.mp4") == pytest.approx(2, abs=0.1)


@pytest.mark.parametrize("candidate", [{"kind": "zoom_blur", "amount": 0.1}])
def test_audition_reads_one_bare_effect_as_a_stack(tmp_path, monkeypatch, candidate):
    seen = Mock(return_value={"sheets": []})
    monkeypatch.setattr("clipflow.picture.trials.visual_audition.audition", seen)
    server = create_server(EditJobs(Workspace(tmp_path)))
    call(server, "compose_layers", action="audition", options=dict(
        video="v.mp4", start_frame=0, duration_frames=6, candidates=[candidate]))
    assert seen.call_args.args[4] == [{"effects": [{"kind": "zoom_blur", "amount": 0.1}]}]


def test_shown_frames_match_when_the_motion_scan_already_read_them(tmp_path):
    from clipflow.source.scenes.cards import create_timed_frame_sheets, source_rate

    path = str(write_video(tmp_path / "v.mp4"))
    capture = cv2.VideoCapture(path)
    frames = {i: capture.read()[1] for i in range(48)}
    capture.release()
    times, plain, reused = [0.0, 0.5, 1.25, 1.9], [], []
    assert source_rate(path) == 24
    expected = create_timed_frame_sheets(path, times, sample_stats=plain)
    del frames[30]  # A frame the scan missed is still decoded.
    assert create_timed_frame_sheets(path, times, sample_stats=reused, decoded=frames) == expected
    assert reused == plain


def test_cards_keep_their_order_when_drawn_in_parallel(tmp_path):
    from clipflow.core.contracts.media import CandidateSegment
    from clipflow.source.scenes import cards

    path = str(write_video(tmp_path / "v.mp4"))
    spans = [CandidateSegment(asset_id="c", file_path=path, source_start=i / 12, source_end=i / 12 + 0.25) for i in range(14)]
    together = cards.create_scene_cards(spans)
    cards._CARDS.clear()
    alone = [cards.create_scene_cards([span])[0].image_bytes for span in spans]
    assert [card.candidate_index for card in together] == list(range(14))
    assert [card.image_bytes for card in together] == alone
