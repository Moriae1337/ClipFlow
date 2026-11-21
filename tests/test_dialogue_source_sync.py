"""A dialogue line opens on its own source shot and cuts away after the first phrase."""

import pytest

from clipflow.dialogue.story.source_sync import first_phrase_end, own_shot, sync_window

# Job 461c4f16: お前は強いから人を助けろ, source 1340.40-1343.56 placed at music 64.00.
WORDS = [
    (1340.40, 1341.10, "お"),
    (1341.10, 1341.30, "前"),
    (1341.30, 1341.52, "は"),
    (1341.52, 1341.84, "強"),
    (1341.84, 1342.04, "い"),
    (1342.04, 1342.26, "から"),
    (1342.26, 1342.52, "人"),
    (1342.52, 1342.78, "を"),
    (1342.78, 1343.02, "助"),
    (1343.02, 1343.22, "け"),
    (1343.22, 1343.56, "ろ"),
]
SHOTS = [(1339.51, 1340.53), (1340.53, 1343.29), (1343.29, 1345.69)]
EVENTS = [64.02, 64.25, 64.46, 64.90, 65.30, 65.74, 66.18, 66.64, 67.03]
SHIFT = 64.0 - 1340.4


def window(mark):
    end, rule = first_phrase_end(WORDS, mark)
    cut = sync_window(SHIFT, 64.0, own_shot(1340.4, 1343.56, SHOTS), end, EVENTS, WORDS)
    return rule, cut


def test_own_shot_is_the_one_overlapping_the_voice_most():
    assert own_shot(1340.4, 1343.56, SHOTS) == (1340.53, 1343.29)
    assert own_shot(10.0, 11.0, SHOTS) is None


def test_marked_phrase_cuts_away_on_the_first_beat_outside_a_word():
    # 66.18 is inside を (source 1342.58), so the cut moves to 66.64, between 助 and け.
    assert window("お前は強いから") == ("marked", pytest.approx((64.25, 66.64)))


def test_phrase_end_is_the_cut_when_every_later_beat_is_inside_a_word():
    words = [*WORDS[:6], (1342.26, 1343.56, "人を助けろ")]
    end, rule = first_phrase_end(words, "お前は強いから")
    cut = sync_window(SHIFT, 64.0, (1340.53, 1343.29), end, EVENTS, words)
    assert (rule, cut) == ("marked", pytest.approx((64.25, 65.86)))


def test_mark_off_a_word_boundary_falls_back_to_the_whole_line_capped_by_the_shot():
    assert window("お前は強いか") == ("whole_line", pytest.approx((64.25, 66.89)))
    assert window(None) == ("whole_line", pytest.approx((64.25, 66.89)))
    assert window("違う") == ("whole_line", pytest.approx((64.25, 66.89)))


def test_pause_or_sentence_end_marks_the_phrase_without_a_model_mark():
    assert first_phrase_end([(0.0, 0.4, "wait"), (0.6, 1.0, "here")]) == (0.4, "pause")
    assert first_phrase_end([(0.0, 0.4, "Go."), (0.4, 1.0, "Now")]) == (0.4, "pause")


def test_no_event_near_the_voice_start_gives_no_sync():
    assert sync_window(0.0, 10.0, (9.0, 14.0), 12.0, [8.0, 12.5]) is None
