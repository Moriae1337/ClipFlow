"""Joined edits: chapter plans on one music clock become one song-length plan and render job."""

import time

import pytest

from clipflow.application.editing.join import join_edit_plans, voice_join_problems
from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.plan import DialogueOverlay, EditPlan, TimelineClip


def plan(start, end, music="song.mp3", cuts=None):
    cuts = cuts or [start, (start + end) / 2, end]
    clips = [TimelineClip(asset_path="video.mp4", source_start=100 + a, source_end=100 + b, timeline_start=a,
                          timeline_end=b) for a, b in zip(cuts, cuts[1:])]
    return EditPlan(music_path=music, music_start=start, music_end=end, clips=clips)


def test_chapters_join_in_music_order_into_one_plan():
    joined = join_edit_plans([plan(10, 20), plan(0, 10), plan(20.0004, 30)])
    assert (joined.music_start, joined.music_end) == (0, 30)
    assert [c.timeline_start for c in joined.clips] == [0, 5, 10, 15, 20.0004, 25.0002]
    assert joined.total_visual_duration == pytest.approx(30, abs=1e-3)


@pytest.mark.parametrize("plans, message", [
    ([plan(0, 10)], "at least two"),
    ([plan(0, 10), plan(10, 20, music="other.mp3")], "same music"),
    ([plan(0, 10), plan(11, 20)], "gap"),
    ([plan(0, 10), plan(9, 20)], "overlap"),
    ([plan(0, 10, cuts=[0, 5, 12]), plan(10, 20)], "outside"),
])
def test_invalid_chapter_sets_are_rejected(plans, message):
    with pytest.raises(ValueError, match=message):
        join_edit_plans(plans)


class Operations:
    """Render stand-in that records the plan it was given."""

    def __init__(self):
        self.rendered = None

    def render(self, job):
        self.rendered = job.result
        path = job.directory / "staged.mp4"
        path.write_bytes(b"mp4")
        return path


def write(tmp_path, name, value):
    (tmp_path / name).write_text(value.model_dump_json(), encoding="utf-8")
    return name


def test_join_job_is_completed_and_renders_the_joined_plan(tmp_path):
    names = [write(tmp_path, "b.json", plan(10, 20)), write(tmp_path, "a.json", plan(0, 10))]
    operations = Operations()
    jobs = EditJobs(Workspace(tmp_path), operations=operations)
    try:
        status = jobs.start_join(names)
        assert status["state"] == "completed" and status["operation"] == "join"
        saved = EditPlan.model_validate_json(open(status["outputs"]["plan"], encoding="utf-8").read())
        assert (saved.music_start, saved.music_end, len(saved.clips)) == (0, 10 * 2, 4)
        assert status["outputs"]["chapter_plans"][0].endswith("b.json")
        jobs.render(status["job_id"])
        deadline = time.monotonic() + 10
        while jobs.status(status["job_id"])["operation_state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        final = jobs.status(status["job_id"])
        assert final["operation_state"] == "completed", final["error"]
        assert final["outputs"]["preview"].endswith("preview.mp4") and operations.rendered == saved
    finally:
        jobs.close()


@pytest.mark.parametrize("plans", [["a.json"], "a.json", ["a.json", "missing.json"], ["a.json", "note.txt"]])
def test_invalid_join_inputs_fail_before_a_job_starts(tmp_path, plans):
    write(tmp_path, "a.json", plan(0, 10))
    (tmp_path / "note.txt").write_text("x", encoding="utf-8")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        with pytest.raises(ValueError):
            jobs.start_join(plans)
        assert not list(tmp_path.glob("**/preview.edit_plan.json"))
    finally:
        jobs.close()


def voiced(start, end, *lines):
    return plan(start, end).model_copy(update=dict(dialogue_overlays=[
        DialogueOverlay(asset_path="voice.wav", source_start=0, source_end=length, timeline_start=at)
        for at, length in lines]))


def test_clean_voice_lines_pass_the_join_check():
    assert voice_join_problems([voiced(0, 10, (2, 3)), voiced(10, 20, (10, 4))]) == []


def test_a_line_past_its_chapter_and_lines_that_overlap_are_named():
    problems = voice_join_problems([voiced(0, 10, (8, 3)), voiced(10, 20, (10.5, 2))])
    assert problems == ["Chapter 0: a line ends at 11.00 s, past the chapter end 10 s",
                        "Lines at 8.00 s and 10.50 s overlap"]
