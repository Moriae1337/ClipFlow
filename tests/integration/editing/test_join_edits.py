"""Joined edits: chapter plans on one music clock become one song-length plan and render job."""


import pytest

from clipflow.core.contracts.plan import DialogueOverlay, EditPlan, TimelineClip
from clipflow.editing.project.project_join import join_edit_plans, voice_join_problems


def plan(start, end, music="song.mp3", cuts=None):
    cuts = cuts or [start, (start + end) / 2, end]
    clips = [TimelineClip(asset_path="video.mp4", source_start=100 + a, source_end=100 + b, timeline_start=a,
                          timeline_end=b) for a, b in zip(cuts, cuts[1:])]
    return EditPlan(music_path=music, music_start=start, music_end=end, clips=clips)


@pytest.mark.parametrize("plans, message", [([plan(0, 10), plan(9, 20)], "overlap")])
def test_invalid_chapter_sets_are_rejected(plans, message):
    with pytest.raises(ValueError, match=message):
        join_edit_plans(plans)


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
